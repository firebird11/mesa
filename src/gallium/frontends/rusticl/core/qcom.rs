// Copyright 2026 raphael-6-12
// SPDX-License-Identifier: MIT

//! Qualcomm Adreno OpenCL program binaries.
//!
//! Some closed camera libraries ship only precompiled Adreno kernels. We parse the Qualcomm
//! container, build an OpenCL C stub with the same kernel signatures (so argument handling and
//! queries work as usual) and hand the original a6xx ISA to the driver as a native compute state
//! (see `pipe/p_qcom_native.h`).
//!
//! Container layout (reverse engineered):
//!  - a section table of 5-dword records `[type, offset, size, count, entsize]`, types in order
//!    from 0; type 0xa is the ISA (8 bytes per instruction, kernels back to back in kernel order,
//!    each ending with `end`), type 6 holds literal constants (`[value, 0, 0, 0, const_dword, ..]`,
//!    entsize 0x28), type 0x25 holds `[?, wgid_regid, wgsize_regid, wgoffset_regid]`.
//!    Per kernel (entry i = kernel i): type 1 (0x50-byte entries) dword 3 is the full register
//!    footprint and dword 4 the half one, type 0x24 dword 1 the branch stack depth; the vendor
//!    driver programs SP_CS_CNTL_0 with exactly these (checked against captures).
//!  - per kernel: its name string (kernels with images: two more dwords), then one record per
//!    argument (read-only images: field 2 is 5, const_dword 0, type 9): 0x90 bytes of
//!    fields `[stride, index, 2, const_dword, size_bits, type_code, ..]` and then the argument's
//!    name and type name concatenated (`pfInpImageXfloat*`), NUL padded up to `stride`.

use mesa_rust_gen::*;

use std::ffi::CString;
use std::fmt::Write;

const ARG_FIELDS: usize = 0x90;
const ARG_BASE_DWORD: u32 = 80; // c20.x

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum QcomArgKind {
    Scalar,
    Global,
    Struct,
    /// read-only image2d_t / image2d_array_t: no const slot, texture/sampler slot t#i/s#i
    /// in order among the read images
    Image,
    /// write-only image: no const slot, IBO slot in order among the write images
    ImageWrite,
}

pub struct QcomArg {
    pub name: String,
    pub type_name: String,
    pub kind: QcomArgKind,
    pub size: u32,
    pub const_dword: u32,
}

pub struct QcomKernel {
    pub name: String,
    pub args: Vec<QcomArg>,
    pub isa: Vec<u64>,
    /// (full regs, half regs, branch stack) from the binary, 0s when absent
    pub regs: (u32, u32, u32),
}

pub struct QcomProgram {
    /// the binary itself, returned for CL_PROGRAM_BINARIES
    pub bin: Vec<u8>,
    /// hash of the binary, keys the per-process build memo (see `program.rs`)
    pub hash: u64,
    pub kernels: Vec<QcomKernel>,
    pub lits: Vec<pipe_qcom_native_lit>,
    pub wgid_regid: u32,
    pub wgsize_regid: u32,
    pub wgoffset_regid: u32,
    pub localid_regid: u32,
}

fn rd(b: &[u8], off: usize) -> Option<u32> {
    b.get(off..off + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
}

/// NUL-terminated printable string starting at `off`.
fn cstr_at(b: &[u8], off: usize) -> Option<&str> {
    let s = b.get(off..)?;
    let end = s.iter().position(|&c| c == 0)?;
    let s = std::str::from_utf8(&s[..end]).ok()?;
    (!s.is_empty() && s.bytes().all(|c| c.is_ascii_graphic() || c == b' ')).then_some(s)
}

/// The printable string that ends right before `off`, allowing NUL padding and a few
/// non-text bytes in between (kernels with images have two extra dwords there).
fn cstr_before(b: &[u8], off: usize) -> Option<&str> {
    let mut end = off;
    while end > 0 && off - end < 16 && !(b[end - 1].is_ascii_graphic() || b[end - 1] == b' ') {
        end -= 1;
    }
    let mut start = end;
    while start > 0 && (b[start - 1].is_ascii_graphic() || b[start - 1] == b' ') {
        start -= 1;
    }
    (start < end && off - end < 16)
        .then(|| std::str::from_utf8(&b[start..end]).ok())
        .flatten()
}

const SCALARS: &[&str] = &[
    "uchar", "char", "ushort", "short", "uint", "int", "ulong", "long", "float", "half", "double",
];

/// Splits `pfInpImageXfloat*` into (`pfInpImageX`, `float*`).
fn split_name_type(s: &str, kind: QcomArgKind) -> Option<(String, String)> {
    if kind == QcomArgKind::Struct {
        let i = s.find("struct ")?;
        return Some((s[..i].to_owned(), s[i..].to_owned()));
    }
    if matches!(kind, QcomArgKind::Image | QcomArgKind::ImageWrite) {
        for t in ["image2d_array_t", "image2d_t", "image1d_t"] {
            if let Some(n) = s.strip_suffix(t) {
                return Some((n.to_owned(), t.to_owned()));
            }
        }
        return None;
    }
    // longest matching base type wins (uint vs int, uchar vs char)
    let mut best: Option<&str> = None;
    for base in SCALARS {
        for vec in ["", "2", "3", "4", "8", "16"] {
            let t = format!("{base}{vec}{}", if kind == QcomArgKind::Global { "*" } else { "" });
            if s.len() > t.len() && s.ends_with(&t) && best.is_none_or(|b| t.len() > b.len()) {
                best = Some(&s[s.len() - t.len()..]);
            }
        }
    }
    let t = best?;
    Some((s[..s.len() - t.len()].to_owned(), t.to_owned()))
}

impl QcomProgram {
    pub fn parse(b: &[u8]) -> Option<Self> {
        // section table: records [type, off, size, count, entsize] with types 0, 1, 2, ..
        let words = b.len() / 4;
        let start = (0..words.saturating_sub(11)).find(|&k| {
            rd(b, k * 4) == Some(0)
                && rd(b, (k + 5) * 4) == Some(1)
                && rd(b, (k + 10) * 4) == Some(2)
                && rd(b, (k + 1) * 4).is_some_and(|o| (o as usize) < b.len())
        })?;
        let mut secs = Vec::new();
        let mut k = start;
        while let (Some(t), Some(o), Some(sz), Some(cnt), Some(es)) = (
            rd(b, k * 4),
            rd(b, (k + 1) * 4),
            rd(b, (k + 2) * 4),
            rd(b, (k + 3) * 4),
            rd(b, (k + 4) * 4),
        ) {
            if t as usize != secs.len() || o as usize > b.len() {
                break;
            }
            secs.push((o as usize, sz as usize, cnt as usize, es as usize));
            k += 5;
        }

        let &(isa_off, isa_size, _, isa_es) = secs.get(0xa)?;
        if isa_es != 8 || isa_off.checked_add(isa_size)? > b.len() || isa_size == 0 {
            return None;
        }
        let instrs: Vec<u64> = b[isa_off..isa_off + isa_size]
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        const END: u64 = 0x0300_0000_0000_0000;
        // cat0 flags an `end` may carry: (sy), (jp), (ss); empty kernels are a lone `(sy)end`
        const END_FLAGS: u64 = 1 << 60 | 1 << 59 | 1 << 44;

        let mut lits = Vec::new();
        if let Some(&(o, _, cnt, es)) = secs.get(6) {
            // entries are at least [value, 0, 0, 0, const_dword]; the count must fit the binary
            if cnt > 0 && (es < 20 || cnt > b.len() / es) {
                return None;
            }
            for i in 0..cnt {
                let r = o + i * es;
                lits.push(pipe_qcom_native_lit {
                    const_dword: rd(b, r + 16)?,
                    value: rd(b, r)?,
                });
            }
        }

        let (wgid, wgsize, wgoffset) = match secs.get(0x25) {
            Some(&(o, sz, ..)) if sz >= 16 => (rd(b, o + 4)?, rd(b, o + 8)?, rd(b, o + 12)?),
            _ => (0xcf, 0xc0, 0xcc),
        };

        // argument records: fields [stride, index, 2, const_dword, bits, type, ..] + name string
        let mut kernels: Vec<QcomKernel> = Vec::new();
        let mut p = 0;
        let mut num_reads = 0;
        let mut num_writes = 0;
        while p + ARG_FIELDS + 4 <= b.len() {
            let (Some(stride), Some(idx), Some(two), Some(cdw), Some(bits), Some(code)) = (
                rd(b, p),
                rd(b, p + 4),
                rd(b, p + 8),
                rd(b, p + 12),
                rd(b, p + 16),
                rd(b, p + 20),
            ) else {
                break;
            };
            let s = stride as usize;
            // image records: field 3 is the slot, texture t#i for reads and UAV i for writes,
            // each counted in arg order
            let is_image = two == 5 && code == 9;
            if !(two == 2 || is_image)
                || !(ARG_FIELDS + 4..=ARG_FIELDS + 256).contains(&s)
                || (!is_image && (cdw < ARG_BASE_DWORD || cdw >= ARG_BASE_DWORD + 4 * (idx + 1)))
            {
                p += 4;
                continue;
            }
            let Some(text) = cstr_at(b, p + ARG_FIELDS) else {
                p += 4;
                continue;
            };
            if idx == 0 {
                // slots are numbered per kernel
                num_reads = 0;
                num_writes = 0;
            }
            // image records: field 7 is the access (1 read, 2 write)
            let access = rd(b, p + 28)?;
            let kind = match code {
                0x9 if is_image && access == 1 => {
                    if cdw != num_reads {
                        return None;
                    }
                    num_reads += 1;
                    QcomArgKind::Image
                }
                0x9 if is_image && access == 2 => {
                    if cdw != num_writes {
                        return None;
                    }
                    num_writes += 1;
                    QcomArgKind::ImageWrite
                }
                0xa => QcomArgKind::Global,
                0xb => QcomArgKind::Struct,
                0x1 | 0x5 => QcomArgKind::Scalar,
                _ => return None, // images, samplers, local memory: not supported yet
            };
            if idx == 0 {
                kernels.push(QcomKernel {
                    name: cstr_before(b, p)?.to_owned(),
                    args: Vec::new(),
                    isa: Vec::new(),
                    regs: (0, 0, 0),
                });
            }
            let kern = kernels.last_mut()?;
            // by-value args are at most a 16-component vector of 64-bit values (128 bytes);
            // structs are passed by address, their size only sizes the copy
            if kern.args.len() != idx as usize || (kind == QcomArgKind::Scalar && bits > 128 * 8) {
                return None;
            }
            let (name, type_name) = split_name_type(text, kind)?;
            kern.args.push(QcomArg {
                name: name,
                type_name: type_name,
                kind: kind,
                size: bits / 8,
                const_dword: cdw,
            });
            p += s;
        }
        if kernels.is_empty() {
            return None;
        }

        // ISA: kernels back to back in kernel order, each ending with `end`
        let entry = |t: usize, i: usize, dw: usize| match secs.get(t) {
            Some(&(o, _, cnt, es)) if i < cnt && dw * 4 + 4 <= es => rd(b, o + i * es + dw * 4),
            _ => None,
        };
        for (i, kern) in kernels.iter_mut().enumerate() {
            if let (Some(full), Some(half)) = (entry(1, i, 3), entry(1, i, 4)) {
                kern.regs = (full, half, entry(0x24, i, 1).unwrap_or(16));
                // SP_CS_CNTL_0 fields: 6-bit footprints, 7-bit branch stack
                if full > 64 || half > 64 || kern.regs.2 > 127 {
                    return None;
                }
            }
        }

        let mut at = 0;
        for kern in &mut kernels {
            let end = at + instrs[at..].iter().position(|&i| i & !END_FLAGS == END)?;
            kern.isa = instrs[at..=end].to_vec();
            at = end + 1;
        }

        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(b, &mut hasher);

        Some(Self {
            bin: b.to_vec(),
            hash: std::hash::Hasher::finish(&hasher),
            kernels: kernels,
            lits: lits,
            wgid_regid: wgid,
            wgsize_regid: wgsize,
            wgoffset_regid: wgoffset,
            localid_regid: 0,
        })
    }

    pub fn kernel(&self, name: &str) -> Option<&QcomKernel> {
        self.kernels.iter().find(|k| k.name == name)
    }

    /// OpenCL C with the same signatures. Every argument is used behind a condition that does
    /// not hold at runtime, so the frontend lays all of them out in the kernel input.
    pub fn stub_source(&self) -> CString {
        let mut src = String::from("// rusticl: stub for a Qualcomm Adreno program binary\n");
        let mut structs = Vec::new();
        for k in &self.kernels {
            for a in &k.args {
                if a.kind == QcomArgKind::Struct && !structs.contains(&a.type_name) {
                    let _ = writeln!(src, "{} {{ uchar b[{}]; }};", a.type_name, a.size.max(1));
                    structs.push(a.type_name.clone());
                }
            }
        }
        for k in &self.kernels {
            let params: Vec<String> = k
                .args
                .iter()
                .map(|a| match a.kind {
                    QcomArgKind::Global => format!("global {} {}", a.type_name, a.name),
                    QcomArgKind::Image => format!("read_only {} {}", a.type_name, a.name),
                    QcomArgKind::ImageWrite => format!("write_only {} {}", a.type_name, a.name),
                    _ => format!("{} {}", a.type_name, a.name),
                })
                .collect();
            let _ = writeln!(src, "kernel void {}({})\n{{", k.name, params.join(", "));
            let _ = writeln!(src, "   if (get_global_size(0) == 0x7fffffffu) {{\n      ulong acc = 0;");
            for a in &k.args {
                let _ = match (a.kind, a.type_name.as_str()) {
                    (QcomArgKind::Global, _) => writeln!(src, "      acc += (ulong){};", a.name),
                    (QcomArgKind::Struct, _) => writeln!(src, "      acc += {}.b[0];", a.name),
                    (QcomArgKind::Image, "image2d_array_t") => {
                        writeln!(src, "      acc += read_imageui({}, (int4)(0)).x;", a.name)
                    }
                    (QcomArgKind::Image, "image1d_t") => {
                        writeln!(src, "      acc += read_imageui({}, 0).x;", a.name)
                    }
                    (QcomArgKind::Image, _) => {
                        writeln!(src, "      acc += read_imageui({}, (int2)(0, 0)).x;", a.name)
                    }
                    // written below, once acc holds every arg
                    (QcomArgKind::ImageWrite, _) => Ok(()),
                    // vector by-value args (uint8 ...): one component keeps the arg live
                    (QcomArgKind::Scalar, t) if t.ends_with(|c: char| c.is_ascii_digit()) => {
                        if t.starts_with("float") {
                            writeln!(src, "      acc += as_uint({}.s0);", a.name)
                        } else if t.starts_with("half") {
                            writeln!(src, "      acc += as_ushort({}.s0);", a.name)
                        } else {
                            writeln!(src, "      acc += (ulong){}.s0;", a.name)
                        }
                    }
                    (_, "float") => writeln!(src, "      acc += as_uint({});", a.name),
                    (_, "half") => writeln!(src, "      acc += as_ushort({});", a.name),
                    _ => writeln!(src, "      acc += (ulong){};", a.name),
                };
            }
            // sinks after the loop: an arg only accumulated after the last sink would be dead
            // and get no kernel input slot
            for a in k.args.iter().filter(|a| a.kind == QcomArgKind::ImageWrite) {
                let coord = match a.type_name.as_str() {
                    "image2d_array_t" => "(int4)(0)",
                    "image1d_t" => "0",
                    _ => "(int2)(0)",
                };
                let _ = writeln!(src, "      write_imageui({}, {coord}, (uint4)(acc));", a.name);
            }
            if let Some(g) = k.args.iter().find(|a| a.kind == QcomArgKind::Global) {
                let _ = writeln!(src, "      *(global ulong *){} = acc;", g.name);
            }
            src.push_str("   }\n}\n");
        }
        CString::new(src).unwrap()
    }
}

/// Qualcomm OpenCL C built-ins (cl_qcom_accelerated_image_ops) used by Android camera kernels.
/// Each forwards to a `noinline` `__rusticl_qcom_*` helper; `rusticl_lower_qcom_image_ops`
/// replaces calls to the helpers it supports (on 8-bit UNORM and P010 plane images only, checked at run time; other
/// formats keep the call) with the hardware texture op before
/// functions are inlined; RUSTICL_DEBUG=qcom_sw_image_ops keeps the software bodies, which match
/// the vendor driver as well (LOG 2026-12-04).
pub const QCOM_BUILTINS_CLC: &str = "\
typedef float2 qcom_box_size_t;
/* Area average of the b.x * b.y box centred on c, partial texels weighted by coverage
 * (matches the vendor driver within 0.001). shortcut: unnormalized sampler only. */
__attribute__((noinline)) float4 __rusticl_qcom_box_filter_f(read_only image2d_t i, sampler_t s, float2 c, float2 b)
{
   float2 lo = c - 0.5f * b, hi = c + 0.5f * b;
   int2 t0 = convert_int2(floor(lo)), t1 = convert_int2(ceil(hi));
   float4 acc = (float4)(0.0f);
   for (int y = t0.y; y < t1.y; y++) {
      float wy = fmin(hi.y, y + 1.0f) - fmax(lo.y, (float)y);
      for (int x = t0.x; x < t1.x; x++) {
         float wx = fmin(hi.x, x + 1.0f) - fmax(lo.x, (float)x);
         acc += wx * wy * read_imagef(i, s, (float2)(x + 0.5f, y + 0.5f));
      }
   }
   return acc / (b.x * b.y);
}
__attribute__((overloadable, always_inline)) float4 qcom_box_filter_imagef(read_only image2d_t i, sampler_t s, float2 c, qcom_box_size_t b)
{ return __rusticl_qcom_box_filter_f(i, s, c, b); }
__attribute__((overloadable, always_inline)) float4 qcom_box_filter_imagef(read_only image2d_t i, sampler_t s, int2 c, qcom_box_size_t b)
{ return __rusticl_qcom_box_filter_f(i, s, convert_float2(c), b); }
typedef image2d_t qcom_weight_image_t;
/* Weight images are created by rusticl with one extra row: (center_x, center_y, separable).
 * Software convolution until the a6xx texture-unit form is emitted. Taps start at
 * floor(coord) - center, each sampled at its texel centre with the caller's sampler.
 * shortcut: assumes an unnormalized sampler, as every known caller uses. */
__attribute__((noinline)) float4 __rusticl_qcom_convolve_f(read_only image2d_t i, sampler_t s, float2 c, read_only image2d_t w)
{
   const sampler_t ws = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
   int kw = get_image_width(w), kh = get_image_height(w) - 1;
   int cx = (int)read_imagef(w, ws, (int2)(0, kh)).x;
   int cy = (int)read_imagef(w, ws, (int2)(1, kh)).x;
   bool sep = read_imagef(w, ws, (int2)(2, kh)).x != 0.0f;
   int ny = sep ? kw : kh;
   float2 o = floor(c) - (float2)(cx, cy) + 0.5f;
   float4 acc = (float4)(0.0f);
   for (int y = 0; y < ny; y++)
      for (int x = 0; x < kw; x++) {
         float k = sep ? read_imagef(w, ws, (int2)(x, 0)).x * read_imagef(w, ws, (int2)(y, 1)).x
                       : read_imagef(w, ws, (int2)(x, y)).x;
         acc += k * read_imagef(i, s, o + (float2)(x, y));
      }
   return acc;
}
__attribute__((overloadable, always_inline)) float4 qcom_convolve_imagef(read_only image2d_t i, sampler_t s, float2 c, qcom_weight_image_t w)
{ return __rusticl_qcom_convolve_f(i, s, c, w); }
__attribute__((overloadable, always_inline)) float4 qcom_convolve_imagef(read_only image2d_t i, sampler_t s, int2 c, qcom_weight_image_t w)
{ return __rusticl_qcom_convolve_f(i, s, convert_float2(c), w); }
#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__attribute__((overloadable, always_inline)) half4 qcom_box_filter_imageh(read_only image2d_t i, sampler_t s, float2 c, qcom_box_size_t b)
{ return convert_half4(__rusticl_qcom_box_filter_f(i, s, c, b)); }
__attribute__((overloadable, always_inline)) half4 qcom_box_filter_imageh(read_only image2d_t i, sampler_t s, int2 c, qcom_box_size_t b)
{ return convert_half4(__rusticl_qcom_box_filter_f(i, s, convert_float2(c), b)); }
__attribute__((overloadable, always_inline)) half4 qcom_convolve_imageh(read_only image2d_t i, sampler_t s, float2 c, qcom_weight_image_t w)
{ return convert_half4(__rusticl_qcom_convolve_f(i, s, c, w)); }
__attribute__((overloadable, always_inline)) half4 qcom_convolve_imageh(read_only image2d_t i, sampler_t s, int2 c, qcom_weight_image_t w)
{ return convert_half4(__rusticl_qcom_convolve_f(i, s, convert_float2(c), w)); }
#endif
";

/// cl_qcom_vector_image_ops, prepended only to sources that call them (each costs compile time).
pub const QCOM_VECTOR_CLC: &str = "\
/* cl_qcom_vector_image_ops: qcom_write_image{f,h}v_<N>x<M>_<fmt>(image, coord, values) writes an N x M block
 * at coord, values row-major, one per pixel (00 = Y planes) or one 2-vector per pixel (01 = UV planes).
 * Per-pixel stores instead of the vendor's one packed store; same bytes on NV12/P010 planes (tools/clre/clvw).
 * P010 values are quantised as the vendor does, (round(v * 1023) << 6), on the plane's 16-bit store.
 * shortcut: 2x2 on linear planes differs from the vendor, whose bottom row lands elsewhere (looks meant for
 * UBWC tiles); TP10 (3x1 n10t) variants are plain per-pixel stores, as rusticl has no TP10 images (they only
 * let programs that also hold TP10 kernels build, as Vidhance's); MIPI (n10m/n12m, u10m/u12m) are missing. */
#define QCOM_WV_00(v) (float4)((v), 0.0f, 0.0f, 1.0f)
#define QCOM_WV_01(v) (float4)((v).x, (v).y, 0.0f, 1.0f)
#define QCOM_WV_N8(v) (v)
#define QCOM_WV_N10(v) (rint((v) * 1023.0f) * (64.0f / 65535.0f))
#define QCOM_WV_1(T, AS, NAME, N, M, CH, Q) \
__attribute__((overloadable, always_inline)) void NAME(write_only image2d_t i, int2 c, AS const T *v) \
{ for (int y = 0; y < M; y++) for (int x = 0; x < N; x++) \
   write_imagef(i, c + (int2)(x, y), CH(Q(convert_##T(v[y * N + x])))); }
#define QCOM_WV(T, NAME, N, M, CH, Q) \
   QCOM_WV_1(T, __private, NAME, N, M, CH, Q) QCOM_WV_1(T, __global, NAME, N, M, CH, Q) \
   QCOM_WV_1(T, __local, NAME, N, M, CH, Q) QCOM_WV_1(T, __constant, NAME, N, M, CH, Q)
#define convert_float(v) (v)
#define convert_float2(v) (v)
QCOM_WV(float, qcom_write_imagefv_2x1_n8n00, 2, 1, QCOM_WV_00, QCOM_WV_N8)
QCOM_WV(float, qcom_write_imagefv_2x2_n8n00, 2, 2, QCOM_WV_00, QCOM_WV_N8)
QCOM_WV(float, qcom_write_imagefv_4x1_n8n00, 4, 1, QCOM_WV_00, QCOM_WV_N8)
QCOM_WV(float, qcom_write_imagefv_4x1, 4, 1, QCOM_WV_00, QCOM_WV_N8)
QCOM_WV(float2, qcom_write_imagefv_2x1_n8n01, 2, 1, QCOM_WV_01, QCOM_WV_N8)
QCOM_WV(float, qcom_write_imagefv_2x1_n10p00, 2, 1, QCOM_WV_00, QCOM_WV_N10)
QCOM_WV(float, qcom_write_imagefv_2x2_n10p00, 2, 2, QCOM_WV_00, QCOM_WV_N10)
QCOM_WV(float, qcom_write_imagefv_4x1_n10p00, 4, 1, QCOM_WV_00, QCOM_WV_N10)
QCOM_WV(float2, qcom_write_imagefv_2x1_n10p01, 2, 1, QCOM_WV_01, QCOM_WV_N10)
QCOM_WV(float, qcom_write_imagefv_3x1_n10t00, 3, 1, QCOM_WV_00, QCOM_WV_N8)
QCOM_WV(float2, qcom_write_imagefv_3x1_n10t01, 3, 1, QCOM_WV_01, QCOM_WV_N8)
#undef convert_float
#undef convert_float2
#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define convert_half(v) convert_float(v)
#define convert_half2(v) convert_float2(v)
QCOM_WV(half, qcom_write_imagehv_2x1_n8n00, 2, 1, QCOM_WV_00, QCOM_WV_N8)
QCOM_WV(half, qcom_write_imagehv_2x2_n8n00, 2, 2, QCOM_WV_00, QCOM_WV_N8)
QCOM_WV(half, qcom_write_imagehv_4x1_n8n00, 4, 1, QCOM_WV_00, QCOM_WV_N8)
QCOM_WV(half2, qcom_write_imagehv_2x1_n8n01, 2, 1, QCOM_WV_01, QCOM_WV_N8)
QCOM_WV(half, qcom_write_imagehv_2x1_n10p00, 2, 1, QCOM_WV_00, QCOM_WV_N10)
QCOM_WV(half, qcom_write_imagehv_2x2_n10p00, 2, 2, QCOM_WV_00, QCOM_WV_N10)
QCOM_WV(half, qcom_write_imagehv_4x1_n10p00, 4, 1, QCOM_WV_00, QCOM_WV_N10)
QCOM_WV(half2, qcom_write_imagehv_2x1_n10p01, 2, 1, QCOM_WV_01, QCOM_WV_N10)
QCOM_WV(half, qcom_write_imagehv_3x1_n10t00, 3, 1, QCOM_WV_00, QCOM_WV_N8)
QCOM_WV(half2, qcom_write_imagehv_3x1_n10t01, 3, 1, QCOM_WV_01, QCOM_WV_N8)
#undef convert_half
#undef convert_half2
#endif
";
