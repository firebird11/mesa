// Copyright 2020 Red Hat.
// SPDX-License-Identifier: MIT

use crate::api::icd::CLResult;
use crate::api::icd::DISPATCH;
use crate::core::device::*;
use crate::core::meta::Meta;
use crate::core::version::*;

use mesa_rust::pipe::screen::ScreenVMAllocation;
use mesa_rust::util;
use mesa_rust::util::vm::VM;
use mesa_rust_gen::*;
use mesa_rust_util::string::char_arr_to_cstr;
use rusticl_opencl_gen::*;

use std::ffi::CString;
use std::cmp;
use std::env;
use std::ffi::c_void;
use std::num::NonZeroU64;
use std::ops::Deref;
use std::ptr;
use std::ptr::addr_of;
use std::ptr::addr_of_mut;
use std::sync::LazyLock;
use std::sync::Mutex;
use std::sync::Once;

/// Maximum size a pixel can be across all supported image formats.
pub const MAX_PIXEL_SIZE_BYTES: u64 = 4 * 4;

pub struct PlatformVM<'a> {
    vm: Mutex<VM>,
    // we make use of the drop to automatically free the reserved VM
    _dev_allocs: Vec<ScreenVMAllocation<'a>>,
}

impl Deref for PlatformVM<'_> {
    type Target = Mutex<VM>;

    fn deref(&self) -> &Self::Target {
        &self.vm
    }
}

#[repr(C)]
pub struct Platform {
    dispatch: &'static cl_icd_dispatch,
    pub dispatch_data: usize,
    pub devs: Vec<Device>,
    pub extension_string: String,
    pub extensions: Vec<cl_name_version>,
    // lifetime has to match the one of devs
    pub vm: Option<PlatformVM<'static>>,
    pub worker_queue: LazyLock<util::queue::Queue>,
    pub meta: LazyLock<Meta>,
}

pub enum PerfDebugLevel {
    None,
    Once,
    Spam,
}

pub struct PlatformDebug {
    pub allow_invalid_spirv: bool,
    pub clc: bool,
    pub max_grid_size: u32,
    pub memory: bool,
    pub nir: bool,
    pub no_variants: bool,
    pub perf: PerfDebugLevel,
    pub program: bool,
    /// run Qualcomm accelerated image built-ins in software instead of the texture unit
    pub qcom_sw_image_ops: bool,
    /// build Qualcomm program binaries through a compiled OpenCL C stub (the old, slow path)
    pub qcom_stub: bool,
    pub reuse_context: bool,
    pub sync_every_event: bool,
    pub validate_spirv: bool,
}

pub struct PlatformFeatures {
    pub fp64: bool,
    pub intel: bool,
}

static PLATFORM_ENV_ONCE: Once = Once::new();
static PLATFORM_ONCE: Once = Once::new();

static mut PLATFORM: Platform = Platform {
    dispatch: &DISPATCH,
    dispatch_data: 0,
    devs: Vec::new(),
    extension_string: String::new(),
    extensions: Vec::new(),
    vm: None,
    worker_queue: LazyLock::new(|| {
        let worker_count = u32::max(util::cpu_count() / 2, 1);
        let max_job_count = worker_count * 8;
        util::queue::Queue::new(c"clctxworker", max_job_count, worker_count)
    }),
    meta: LazyLock::new(|| Meta::new(&Platform::get().devs)),
};
static mut PLATFORM_DBG: PlatformDebug = PlatformDebug {
    allow_invalid_spirv: false,
    clc: false,
    max_grid_size: 0,
    memory: false,
    nir: false,
    no_variants: false,
    perf: PerfDebugLevel::None,
    program: false,
    qcom_sw_image_ops: false,
    qcom_stub: false,
    reuse_context: true,
    sync_every_event: false,
    validate_spirv: false,
};
static mut PLATFORM_FEATURES: PlatformFeatures = PlatformFeatures {
    fp64: false,
    intel: false,
};

fn load_env() {
    // SAFETY: no other references exist at this point
    let debug = unsafe { &mut *addr_of_mut!(PLATFORM_DBG) };
    if let Ok(debug_flags) = env::var("RUSTICL_DEBUG") {
        for flag in debug_flags.split(',') {
            match flag {
                "allow_invalid_spirv" => debug.allow_invalid_spirv = true,
                "clc" => debug.clc = true,
                "memory" => debug.memory = true,
                "nir" => debug.nir = true,
                "no_reuse_context" => debug.reuse_context = false,
                "no_variants" => debug.no_variants = true,
                "perf" => debug.perf = PerfDebugLevel::Once,
                "perfspam" => debug.perf = PerfDebugLevel::Spam,
                "program" => debug.program = true,
                "qcom_sw_image_ops" => debug.qcom_sw_image_ops = true,
                "qcom_stub" => debug.qcom_stub = true,
                "sync" => debug.sync_every_event = true,
                "validate" => debug.validate_spirv = true,
                "" => (),
                _ => eprintln!("Unknown RUSTICL_DEBUG flag found: {}", flag),
            }
        }
    }

    debug.max_grid_size = env::var("RUSTICL_MAX_WORK_GROUPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(u32::MAX);

    // SAFETY: no other references exist at this point
    let features = unsafe { &mut *addr_of_mut!(PLATFORM_FEATURES) };
    if let Ok(feature_flags) = env::var("RUSTICL_FEATURES") {
        for flag in feature_flags.split(',') {
            match flag {
                "fp64" => features.fp64 = true,
                "intel" => features.intel = true,
                "" => (),
                _ => eprintln!("Unknown RUSTICL_FEATURES flag found: {}", flag),
            }
        }
    }
}

/// Android: report the vendor driver's identity (B10). On by default; off with
/// RUSTICL_QCOM_IDENTITY=false or the property debug.mesa.rusticl.qcom.identity=false (vendor processes
/// get no env), read once per process.
pub fn qcom_identity() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        unsafe extern "C" {
            fn debug_get_bool_option(name: *const std::ffi::c_char, dfault: bool) -> bool;
        }
        cfg!(target_os = "android")
            && unsafe { debug_get_bool_option(c"RUSTICL_QCOM_IDENTITY".as_ptr(), true) }
    });
    *ON
}

/// Android keeps Mesa's disk caches off and has no directory every process may write, so pick one per
/// process, never shared between apps and services: an app's own code_cache (cleared on app updates) or
/// the camera service's /data/vendor/camera (camera-only; the camera provider builds most OpenCL source).
/// Other processes keep Mesa's default (off). MESA_SHADER_CACHE_DIR / _DISABLE still take precedence.
fn android_cache_dir() -> Option<CString> {
    use std::os::unix::fs::MetadataExt;
    if !cfg!(target_os = "android") {
        return None;
    }
    // /proc/self belongs to the process's uid
    let uid = std::fs::metadata("/proc/self").ok()?.uid();
    let dir = match uid {
        // AID_CAMERASERVER: the camera provider
        1047 => "/data/vendor/camera".to_owned(),
        // apps: /data/user/<user>/<package>/code_cache, package from the process name ("pkg:proc")
        u if u % 100000 >= 10000 => {
            let cmdline = std::fs::read("/proc/self/cmdline").ok()?;
            let name = cmdline.split(|&b| b == 0 || b == b':').next()?;
            let pkg = std::str::from_utf8(name).ok()?;
            format!("/data/user/{}/{pkg}/code_cache", u / 100000)
        }
        _ => return None,
    };
    std::fs::metadata(&dir).ok()?.is_dir().then_some(())?;
    CString::new(dir).ok()
}

impl Platform {
    pub fn as_ptr(&self) -> cl_platform_id {
        ptr::from_ref(self) as cl_platform_id
    }

    pub fn get() -> &'static Self {
        debug_assert!(PLATFORM_ONCE.is_completed());
        // SAFETY: no mut references exist at this point
        unsafe { &*addr_of!(PLATFORM) }
    }

    /// # Safety
    ///
    /// The caller needs to guarantee that there is no concurrent access on the platform
    unsafe fn get_mut() -> &'static mut Self {
        debug_assert!(PLATFORM_ONCE.is_completed());
        // SAFETY: the caller has to guarantee it's safe to call
        unsafe { &mut *addr_of_mut!(PLATFORM) }
    }

    pub fn dbg() -> &'static PlatformDebug {
        debug_assert!(PLATFORM_ENV_ONCE.is_completed());
        unsafe { &*addr_of!(PLATFORM_DBG) }
    }

    pub fn features() -> &'static PlatformFeatures {
        debug_assert!(PLATFORM_ENV_ONCE.is_completed());
        unsafe { &*addr_of!(PLATFORM_FEATURES) }
    }

    fn alloc_vm(devs: &[Device]) -> Option<PlatformVM<'_>> {
        // We support buffer SVM only on 64 bit platforms
        if cfg!(not(target_pointer_width = "64")) {
            return None;
        }

        // No need to check system SVM devices
        let devs = devs
            .iter()
            .filter(|dev| !dev.system_svm_supported() && dev.svm_supported());

        let (start, end) = devs.clone().filter_map(|dev| dev.vm_alloc_range()).reduce(
            |(min_a, max_a), (min_b, max_b)| (cmp::max(min_a, min_b), cmp::min(max_a, max_b)),
        )?;

        // Allocate 1/8 of the available VM. No specific reason for this limit. Might have to bump
        // this later, but it's probably fine as there is plenty of VM available.
        let mut size = NonZeroU64::new((end.get() / 8).next_power_of_two())?;
        let mut base = size;
        if start > size {
            // The device only accepts addresses in a window high up (e.g. KGSL's SVM range):
            // take the largest naturally aligned power-of-two block inside [start, end).
            let half = (end.get() - start.get()) / 2;
            if half == 0 {
                return None;
            }
            size = NonZeroU64::new(1u64 << (63 - half.leading_zeros()))?;
            base = NonZeroU64::new(start.get().next_multiple_of(size.get()))?;
            if base.get() + size.get() > end.get() {
                return None;
            }
        }

        let mut allocs = Vec::new();
        for dev in devs {
            allocs.push(dev.screen().alloc_vm(base, size)?);
        }

        Some(PlatformVM {
            vm: Mutex::new(VM::new(base, size)),
            _dev_allocs: allocs,
        })
    }

    fn init(&'static mut self) {
        // Android: stderr of vendor processes goes nowhere, so a panic (which aborts in our
        // extern "C" entry points) would leave no trace. Forward panics to logcat.
        #[cfg(target_os = "android")]
        {
            unsafe extern "C" {
                fn mesa_log(level: std::ffi::c_int, tag: *const std::ffi::c_char,
                            format: *const std::ffi::c_char, ...);
            }
            let default = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                let thread = std::thread::current();
                let msg = format!(
                    "panic in thread {}: {info}\n{}",
                    thread.name().unwrap_or("?"),
                    std::backtrace::Backtrace::force_capture()
                );
                if let Ok(msg) = std::ffi::CString::new(msg.replace('\0', " ")) {
                    // MESA_LOG_ERROR = 0
                    unsafe { mesa_log(0, c"rusticl".as_ptr(), c"%s".as_ptr(), msg.as_ptr()) };
                }
                default(info);
            }));
        }

        unsafe {
            glsl_type_singleton_init_or_ref();
        }

        // before the devices: their screens create the driver's shader cache
        if let Some(dir) = android_cache_dir() {
            // leaked: the caches keep using it for the life of the process
            unsafe { mesa_rust_gen::disk_cache_set_default_dir(dir.into_raw()) };
        }

        self.devs = Device::all();

        self.vm = Self::alloc_vm(&self.devs);

        if self
            .devs
            .iter()
            .any(|dev| !dev.system_svm_supported() && dev.svm_supported())
            && self.vm.is_none()
        {
            // TODO: in theory we should also remove the exposed SVM extension, but...
            eprintln!("rusticl: could not initialize SVM support");
        }

        let mut exts_str: Vec<&str> = Vec::new();
        let mut add_ext = |major, minor, patch, ext: &'static str| {
            self.extensions
                .push(mk_cl_version_ext(major, minor, patch, ext));
            exts_str.push(ext);
        };

        // Add all platform extensions we don't expect devices to advertise.
        add_ext(2, 0, 0, "cl_khr_icd");

        let mut exts;
        if let Some((first, rest)) = self.devs.split_first() {
            exts = first.extensions.clone();

            for dev in rest {
                // This isn't fast, but the lists are small, so it doesn't really matter.
                exts.retain(|ext| dev.extensions.contains(ext));
            }

            // Now that we found all extensions supported by all devices, we push them to the
            // platform.
            for ext in &exts {
                exts_str.push(
                    // SAFETY: ext.name contains a nul terminated string.
                    unsafe { char_arr_to_cstr(&ext.name) }.to_str().unwrap(),
                );
                self.extensions.push(*ext);
            }
        }

        self.extension_string = exts_str.join(" ");
    }

    /// Updates the dispatch_data of the platform and all devices.
    ///
    /// This function is only supposed to be called once, but we don't really care about that.
    pub fn init_icd_dispatch_data(&mut self, dispatch_data: *mut c_void) {
        let dispatch_data = dispatch_data as usize;
        self.dispatch_data = dispatch_data;
        for dev in &mut self.devs {
            dev.base.dispatch_data = dispatch_data;
        }
    }

    pub fn init_once() {
        PLATFORM_ENV_ONCE.call_once(load_env);
        // SAFETY: no concurrent static mut access due to std::Once
        #[allow(static_mut_refs)]
        PLATFORM_ONCE.call_once(|| unsafe { PLATFORM.init() });

        // Meta (built-in fill kernels) initializes on its first fill: building it loads libclc,
        // ~0.8 s on a phone, which apps running only precompiled Qualcomm kernels never need.
    }

    pub fn all_devs_have_semaphores(&self) -> bool {
        self.devs.iter().all(|dev| dev.are_semaphores_supported())
    }

    pub fn all_devs_have_external_semaphores(&self) -> bool {
        self.devs
            .iter()
            .all(|dev| dev.are_external_semaphores_supported())
    }
}

impl Drop for Platform {
    fn drop(&mut self) {
        unsafe {
            glsl_type_singleton_decref();
        }
    }
}

pub trait GetPlatformRef {
    /// # Safety
    ///
    /// The caller needs to guarantee that there is no concurrent access on the platform
    unsafe fn get_mut(&self) -> CLResult<&'static mut Platform>;
    fn get_ref(&self) -> CLResult<&'static Platform>;
}

impl GetPlatformRef for cl_platform_id {
    unsafe fn get_mut(&self) -> CLResult<&'static mut Platform> {
        if !self.is_null() && *self == Platform::get().as_ptr() {
            // SAFETY: the caller has to guarantee it's safe to call
            Ok(unsafe { Platform::get_mut() })
        } else {
            Err(CL_INVALID_PLATFORM)
        }
    }

    fn get_ref(&self) -> CLResult<&'static Platform> {
        if !self.is_null() && *self == Platform::get().as_ptr() {
            Ok(Platform::get())
        } else {
            Err(CL_INVALID_PLATFORM)
        }
    }
}

#[macro_export]
macro_rules! perf_warning {
    (@PRINT $format:tt, $($arg:tt)*) => {
        eprintln!(std::concat!("=== Rusticl perf warning: ", $format, " ==="), $($arg)*)
    };

    ($format:tt $(, $arg:tt)*) => {
        match $crate::core::platform::Platform::dbg().perf {
            $crate::core::platform::PerfDebugLevel::Once => {
                static PERF_WARN_ONCE: std::sync::Once = std::sync::Once::new();
                PERF_WARN_ONCE.call_once(|| {
                    perf_warning!(@PRINT $format, $($arg)*);
                })
            },
            $crate::core::platform::PerfDebugLevel::Spam => perf_warning!(@PRINT $format, $($arg)*),
            _ => (),
        }
    };
}

#[macro_export]
macro_rules! rusticl_warn_once {
    (@PRINT $format:tt, $($arg:tt)*) => {
        eprintln!(std::concat!("=== Rusticl warning: ", $format, " ==="), $($arg)*)
    };

    ($format:tt $(, $arg:tt)*) => {
        static WARN_ONCE: std::sync::Once = std::sync::Once::new();
        WARN_ONCE.call_once(|| {
            rusticl_warn_once!(@PRINT $format, $($arg)*);
        });
    };
}
