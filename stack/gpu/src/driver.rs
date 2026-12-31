//! The calls of NVIDIA's driver, loaded when a program asks for a GPU, so that a program that has this crate starts on
//! a machine with no driver. **Each declaration here is taken from `cuda.h` and trusted**, as is the driver.

use crate::Error;
use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void};

pub type Handle = *mut c_void;
/// An address in the device's memory.
pub type Address = u64;

#[cfg(windows)]
pub(crate) mod platform {
    use std::ffi::{c_char, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    /// The driver's installer puts it there, and nowhere else is searched, so a file of this name beside the program
    /// isn't loaded.
    const SYSTEM32: u32 = 0x800;

    pub fn open() -> Option<*mut c_void> {
        let name: Vec<u16> = "nvcuda.dll\0".encode_utf16().collect();
        // SAFETY: the name ends in 0, and the other arguments are as the function's page asks.
        let library = unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), SYSTEM32) };
        (!library.is_null()).then_some(library)
    }

    /// # Safety
    ///
    /// `library` is from `open`, and `name` ends in 0.
    pub unsafe fn symbol(library: *mut c_void, name: &str) -> *mut c_void {
        // SAFETY: as the caller says.
        unsafe { GetProcAddress(library, name.as_ptr().cast()) }
    }
}

#[cfg(target_os = "linux")]
pub(crate) mod platform {
    use std::ffi::{c_char, c_int, c_void};

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    const RTLD_NOW: c_int = 2;

    pub fn open() -> Option<*mut c_void> {
        // Standard soname first, then Jetson/L4T Tegra paths for headless/minimal environments.
        const CANDIDATES: [&std::ffi::CStr; 5] = [
            c"libcuda.so.1",
            c"/usr/lib/aarch64-linux-gnu/libcuda.so.1",
            c"/usr/lib/aarch64-linux-gnu/nvidia/libcuda.so.1",
            c"/usr/lib/aarch64-linux-gnu/tegra/libcuda.so.1",
            c"/opt/nvidia/l4t-gpu-libs/nvgpu/libcuda.so.1",
        ];
        for name in CANDIDATES {
            // SAFETY: each candidate is a static NUL-terminated CStr.
            let library = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
            if !library.is_null() {
                return Some(library);
            }
        }
        None
    }

    /// # Safety
    ///
    /// `library` is from `open`, and `name` ends in 0.
    pub unsafe fn symbol(library: *mut c_void, name: &str) -> *mut c_void {
        // SAFETY: as the caller says.
        unsafe { dlsym(library, name.as_ptr().cast()) }
    }
}

/// There is no CUDA driver for the other systems.
#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) mod platform {
    use std::ffi::c_void;

    pub fn open() -> Option<*mut c_void> {
        None
    }

    /// # Safety
    ///
    /// Nothing: `open` gives no library.
    pub unsafe fn symbol(_library: *mut c_void, _name: &str) -> *mut c_void {
        std::ptr::null_mut()
    }
}

macro_rules! api {
    ($($field:ident = $symbol:literal ($($argument:ty),*);)*) => {
        pub struct Api {
            $(pub $field: unsafe extern "system" fn($($argument),*) -> c_int,)*
            pub managed: Option<ManagedApi>,
            pub graphs: Result<GraphApi, &'static str>,
        }

        impl Api {
            /// The driver's functions. The library stays loaded until the process ends, so they stay good.
            pub fn load() -> Result<Api, Error> {
                let library = platform::open().ok_or(Error::NoDriver)?;
                Ok(Api {
                    $($field: {
                        // SAFETY: the library is from `open`, and the name ends in 0.
                        let symbol = unsafe { platform::symbol(library, concat!($symbol, "\0")) };
                        if symbol.is_null() {
                            return Err(Error::OldDriver($symbol));
                        }
                        // SAFETY: `cuda.h` declares the function of this name with these types.
                        unsafe { std::mem::transmute::<*mut c_void, unsafe extern "system" fn($($argument),*) -> c_int>(symbol) }
                    },)*
                    managed: ManagedApi::try_load(library),
                    graphs: GraphApi::load(library),
                })
            }
        }
    };
}

macro_rules! optional_api {
    ($name:ident { $($field:ident = $symbol:literal ($($argument:ty),*);)* }) => {
        pub struct $name {
            $(pub $field: unsafe extern "system" fn($($argument),*) -> c_int,)*
        }

        impl $name {
            fn load(library: *mut c_void) -> Result<$name, &'static str> {
                Ok($name {
                    $($field: {
                        // SAFETY: `library` is from `open`, and the name ends in 0.
                        let symbol = unsafe { platform::symbol(library, concat!($symbol, "\0")) };
                        if symbol.is_null() {
                            return Err($symbol);
                        }
                        // SAFETY: `cuda.h` declares the function of this name with these types.
                        unsafe { std::mem::transmute::<*mut c_void, unsafe extern "system" fn($($argument),*) -> c_int>(symbol) }
                    },)*
                })
            }
        }
    };
}

optional_api! {
    GraphApi {
        stream_begin_capture = "cuStreamBeginCapture_v2"(Handle, c_int);
        stream_end_capture = "cuStreamEndCapture"(Handle, *mut Handle);
        graph_instantiate = "cuGraphInstantiateWithFlags"(*mut Handle, Handle, c_ulonglong);
        graph_launch = "cuGraphLaunch"(Handle, Handle);
        graph_destroy = "cuGraphDestroy"(Handle);
        graph_exec_destroy = "cuGraphExecDestroy"(Handle);
    }
}

api! {
    init = "cuInit"(c_uint);
    device_get = "cuDeviceGet"(*mut c_int, c_int);
    device_get_name = "cuDeviceGetName"(*mut c_char, c_int, c_int);
    device_get_attribute = "cuDeviceGetAttribute"(*mut c_int, c_int, c_int);
    context_retain = "cuDevicePrimaryCtxRetain"(*mut Handle, c_int);
    context_release = "cuDevicePrimaryCtxRelease_v2"(c_int);
    context_set_current = "cuCtxSetCurrent"(Handle);
    context_synchronize = "cuCtxSynchronize"();
    module_load = "cuModuleLoadDataEx"(*mut Handle, *const c_void, c_uint, *mut c_int, *mut *mut c_void);
    module_unload = "cuModuleUnload"(Handle);
    module_get_function = "cuModuleGetFunction"(*mut Handle, Handle, *const c_char);
    memory_allocate = "cuMemAlloc_v2"(*mut Address, usize);
    memory_free = "cuMemFree_v2"(Address);
    host_allocate = "cuMemHostAlloc"(*mut *mut c_void, usize, c_uint);
    host_free = "cuMemFreeHost"(*mut c_void);
    copy_to_device = "cuMemcpyHtoD_v2"(Address, *const c_void, usize);
    copy_to_host = "cuMemcpyDtoH_v2"(*mut c_void, Address, usize);
    copy_to_device_later = "cuMemcpyHtoDAsync_v2"(Address, *const c_void, usize, Handle);
    copy_to_host_later = "cuMemcpyDtoHAsync_v2"(*mut c_void, Address, usize, Handle);
    stream_create = "cuStreamCreate"(*mut Handle, c_uint);
    stream_synchronize = "cuStreamSynchronize"(Handle);
    stream_destroy = "cuStreamDestroy_v2"(Handle);
    event_create = "cuEventCreate"(*mut Handle, c_uint);
    event_record = "cuEventRecord"(Handle, Handle);
    event_synchronize = "cuEventSynchronize"(Handle);
    event_elapsed = "cuEventElapsedTime"(*mut f32, Handle, Handle);
    event_destroy = "cuEventDestroy_v2"(Handle);
    launch = "cuLaunchKernel"(
        Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void
    );
}

/// Optional CUDA Managed (Unified) Memory API, used for zero-copy host/GPU sharing on Jetson Orin.
pub struct ManagedApi {
    pub memory_alloc_managed: unsafe extern "system" fn(*mut Address, usize, c_uint) -> c_int,
}

impl ManagedApi {
    fn try_load(library: *mut c_void) -> Option<Self> {
        // SAFETY: `library` is from `platform::open`, and the name ends in 0.
        let sym = unsafe { platform::symbol(library, "cuMemAllocManaged\0") };
        if sym.is_null() {
            return None;
        }
        // SAFETY: `cuda.h` declares `CUresult cuMemAllocManaged(CUdeviceptr*, size_t, unsigned int)`.
        let memory_alloc_managed = unsafe {
            std::mem::transmute::<*mut c_void, unsafe extern "system" fn(*mut Address, usize, c_uint) -> c_int>(sym)
        };
        Some(ManagedApi { memory_alloc_managed })
    }
}

pub const CU_MEM_ATTACH_GLOBAL: c_uint = 1;
pub const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY: c_int = 83;
