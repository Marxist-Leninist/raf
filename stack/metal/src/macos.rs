// SPDX-License-Identifier: Apache-2.0

//! The Metal calls for one synchronous dispatch. No Objective-C object leaves the pool.

use super::{Error, THREADS};
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr::null_mut;

type Id = *mut c_void;
type Sel = *const c_void;

// MTLSize has three NSUInteger fields, even for a one-dimensional grid.
#[repr(C)]
struct Size {
    width: usize,
    height: usize,
    depth: usize,
}

// Apple asks a command-line program to link CoreGraphics, or there may be no default device.
#[link(name = "CoreGraphics", kind = "framework")]
#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

#[link(name = "Foundation", kind = "framework")]
#[link(name = "objc")]
unsafe extern "C" {
    fn objc_autoreleasePoolPush() -> Id;
    fn objc_autoreleasePoolPop(pool: Id);
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
}

// As in stack/foreign, call objc_msgSend with each method's actual signature.
// In particular, the two MTLSize arguments are passed by value.
#[allow(clashing_extern_declarations)]
unsafe extern "C" {
    #[link_name = "objc_msgSend"]
    fn get(obj: Id, sel: Sel) -> Id;
    #[link_name = "objc_msgSend"]
    fn number(obj: Id, sel: Sel) -> usize;
    #[link_name = "objc_msgSend"]
    fn action(obj: Id, sel: Sel);
    #[link_name = "objc_msgSend"]
    fn string(class: Id, sel: Sel, text: *const c_char) -> Id;
    #[link_name = "objc_msgSend"]
    fn library(device: Id, sel: Sel, source: Id, options: Id, error: *mut Id) -> Id;
    #[link_name = "objc_msgSend"]
    fn function(library: Id, sel: Sel, name: Id) -> Id;
    #[link_name = "objc_msgSend"]
    fn pipeline(device: Id, sel: Sel, function: Id, error: *mut Id) -> Id;
    #[link_name = "objc_msgSend"]
    fn buffer(device: Id, sel: Sel, bytes: *const u32, length: usize, options: usize) -> Id;
    #[link_name = "objc_msgSend"]
    fn set_pipeline(encoder: Id, sel: Sel, state: Id);
    #[link_name = "objc_msgSend"]
    fn set_buffer(encoder: Id, sel: Sel, buffer: Id, offset: usize, index: usize);
    #[link_name = "objc_msgSend"]
    fn set_bytes(encoder: Id, sel: Sel, bytes: *const u32, length: usize, index: usize);
    #[link_name = "objc_msgSend"]
    fn dispatch(encoder: Id, sel: Sel, groups: Size, threads: Size);
}

fn sel(name: &CStr) -> Sel {
    // SAFETY: the name is nul-terminated and the runtime interns it.
    unsafe { sel_registerName(name.as_ptr()) }
}

struct Pool(Id);

impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: run_with_source owns this pool on the thread that pushed it.
        unsafe { objc_autoreleasePoolPop(self.0) }
    }
}

// Balance one Create or new result, including on an early return.
struct Owned(Id);

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: this is a retained object or nil. Objective-C ignores release on nil.
        unsafe { action(self.0, sel(c"release")) }
    }
}

unsafe fn reason(error: Id, operation: &str) -> String {
    // SAFETY: error is an NSError or nil. Copy the text before the pool drains.
    unsafe {
        let description = get(error, sel(c"localizedDescription"));
        let text = get(description, sel(c"UTF8String")).cast::<c_char>();
        if text.is_null() {
            return operation.to_owned();
        }
        format!("{operation}: {}", CStr::from_ptr(text).to_string_lossy())
    }
}

pub(super) fn run(a: &[u32], b: &[u32], groups: usize) -> Result<Vec<u32>, Error> {
    run_with_source(a, b, groups, include_str!("add.metal"))
}

fn run_with_source(a: &[u32], b: &[u32], groups: usize, source: &str) -> Result<Vec<u32>, Error> {
    let source = CString::new(source).map_err(|_| Error::Build("nul in kernel source".into()))?;
    // SAFETY: selectors and signatures above match the Metal and Foundation methods.
    // The returned objects live until their Owned guard drops or the pool drains.
    // Only the fixed kernel below and an invalid source in a test reach the compiler.
    unsafe {
        let _pool = Pool(objc_autoreleasePoolPush());
        let device = Owned(MTLCreateSystemDefaultDevice());
        if device.0.is_null() {
            return Err(Error::Unavailable);
        }
        let bytes = size_of_val(a);
        if bytes > number(device.0, sel(c"maxBufferLength")) {
            return Err(Error::TooLong);
        }

        let class = objc_getClass(c"NSString".as_ptr());
        let source = string(class, sel(c"stringWithUTF8String:"), source.as_ptr());
        let name = string(class, sel(c"stringWithUTF8String:"), c"vector_add".as_ptr());
        if source.is_null() || name.is_null() {
            return Err(Error::Build("could not create the source or function name".into()));
        }
        let mut error = null_mut();
        let lib = Owned(library(device.0, sel(c"newLibraryWithSource:options:error:"), source, null_mut(), &mut error));
        if lib.0.is_null() {
            return Err(Error::Build(reason(error, "compile")));
        }
        let kernel = Owned(function(lib.0, sel(c"newFunctionWithName:"), name));
        if kernel.0.is_null() {
            return Err(Error::Build("vector_add is missing".into()));
        }
        error = null_mut();
        let state = Owned(pipeline(device.0, sel(c"newComputePipelineStateWithFunction:error:"), kernel.0, &mut error));
        if state.0.is_null() {
            return Err(Error::Build(reason(error, "create pipeline")));
        }
        if number(state.0, sel(c"maxTotalThreadsPerThreadgroup")) < THREADS {
            return Err(Error::Runtime("threadgroup exceeds the pipeline limit".into()));
        }

        // All three buffers copy their initial contents. Option 0 is MTLStorageModeShared.
        // Leave a different value in every output slot so a skipped write is visible.
        let mut out: Vec<u32> = a.iter().zip(b).map(|(x, y)| !x.wrapping_add(*y)).collect();
        let make = |values: &[u32]| {
            let buf = Owned(buffer(
                device.0,
                sel(c"newBufferWithBytes:length:options:"),
                values.as_ptr(),
                size_of_val(values),
                0,
            ));
            if buf.0.is_null() { Err(Error::Runtime("allocate buffer".into())) } else { Ok(buf) }
        };
        let left = make(a)?;
        let right = make(b)?;
        let result = make(&out)?;
        let queue = Owned(get(device.0, sel(c"newCommandQueue")));
        let command = get(queue.0, sel(c"commandBuffer"));
        let encoder = get(command, sel(c"computeCommandEncoder"));
        if encoder.is_null() {
            return Err(Error::Runtime("create command queue, buffer or encoder".into()));
        }
        set_pipeline(encoder, sel(c"setComputePipelineState:"), state.0);
        for (index, buf) in [left.0, right.0, result.0].into_iter().enumerate() {
            set_buffer(encoder, sel(c"setBuffer:offset:atIndex:"), buf, 0, index);
        }
        let len = a.len() as u32;
        set_bytes(encoder, sel(c"setBytes:length:atIndex:"), &len, size_of_val(&len), 3);
        let line = |width| Size { width, height: 1, depth: 1 };
        dispatch(encoder, sel(c"dispatchThreadgroups:threadsPerThreadgroup:"), line(groups), line(THREADS));
        action(encoder, sel(c"endEncoding"));
        action(command, sel(c"commit"));
        action(command, sel(c"waitUntilCompleted"));
        const COMPLETED: usize = 4;
        if number(command, sel(c"status")) != COMPLETED {
            return Err(Error::Runtime(reason(get(command, sel(c"error")), "command buffer")));
        }
        let data = get(result.0, sel(c"contents")).cast::<u32>();
        if data.is_null() {
            return Err(Error::Runtime("read shared buffer".into()));
        }
        // SAFETY: the GPU has finished. The initialized buffer is still owned, is
        // aligned for uint, has out.len() words and is separate from the Vec.
        data.copy_to_nonoverlapping(out.as_mut_ptr(), out.len());
        Ok(out)
    }
}

#[cfg(test)]
pub(super) fn invalid_source() -> Result<Vec<u32>, Error> {
    run_with_source(&[1], &[2], 1, "kernel void invalid(")
}
