/*
 * Copyright © 2026 raphael-6-12
 * SPDX-License-Identifier: MIT
 */

/*
 * Native compute kernels taken from Qualcomm Adreno OpenCL program binaries.
 *
 * Some closed camera libraries ship only precompiled Adreno kernels. Their
 * a6xx ISA runs on freedreno unchanged when it is launched with the ABI the
 * Qualcomm compiler assumed: kernel argument i in const vec4 c(20+i) (64-bit
 * pointers in .xy), by-value structs passed as a pointer to a copy, literal
 * constants preloaded, separate (non-merged) half/full register files, and
 * workgroup id / size / id*size preloaded in high registers. Read-only images
 * take no const slot; they are texture/sampler slots t#i/s#i in arg order.
 * Write images take no const slot either; the ISA stores to non-bindless UAV
 * slot i (the i-th write image), which is shader image i of the frontend.
 *
 * A frontend passes a struct pipe_qcom_native_cs as pipe_compute_state::prog
 * with ir_type PIPE_SHADER_IR_NATIVE_QCOM. The driver copies what it needs.
 */

#ifndef P_QCOM_NATIVE_H
#define P_QCOM_NATIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum pipe_qcom_native_arg_kind {
   PIPE_QCOM_NATIVE_ARG_SCALAR = 0,  /* value bytes copied into the slot */
   PIPE_QCOM_NATIVE_ARG_GLOBAL = 1,  /* 64-bit global address */
   PIPE_QCOM_NATIVE_ARG_STRUCT = 2,  /* by value: driver uploads a copy, slot gets its address */
};

struct pipe_qcom_native_arg {
   uint32_t input_offset; /* byte offset of the value in the frontend's kernel input */
   uint32_t size;         /* bytes */
   uint32_t const_dword;  /* destination const dword (c20.x = 80) */
   uint32_t kind;         /* enum pipe_qcom_native_arg_kind */
};

struct pipe_qcom_native_lit {
   uint32_t const_dword;
   uint32_t value;
};

struct pipe_qcom_native_cs {
   uint32_t magic;            /* PIPE_QCOM_NATIVE_MAGIC */
   const uint64_t *isa;       /* a6xx instructions, ending with 'end' */
   uint32_t isa_instrs;
   uint32_t wgid_regid;       /* a3xx regid, e.g. 0xcf = r51.w */
   uint32_t wgsize_regid;     /* 0xc0 = r48.x */
   uint32_t wgoffset_regid;   /* 0xcc = r51.x */
   uint32_t localid_regid;    /* 0x00 = r0.x */
   uint32_t num_lits;
   const struct pipe_qcom_native_lit *lits;
   uint32_t num_args;
   const struct pipe_qcom_native_arg *args;
   uint32_t input_size;       /* size of the frontend's kernel input buffer */
   uint32_t num_images;       /* read-only images, bound at t#0.. / s#0.. in arg order */
   uint32_t num_uavs;         /* write images, non-bindless UAV slots 0.. in arg order */
   uint32_t full_regs;        /* register footprint from the binary (vec4s), 0 = unknown */
   uint32_t half_regs;
   uint32_t branchstack;
};

#define PIPE_QCOM_NATIVE_MAGIC 0x51434e31 /* "QCN1" */

#ifdef __cplusplus
}
#endif

#endif
