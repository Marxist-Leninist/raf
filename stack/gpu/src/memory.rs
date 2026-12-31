//! The device's memory, and memory of the host that stays where it is, for copies that go on while the host does.

use crate::driver::{self, Address};
use std::ops::{Deref, DerefMut};
use crate::{result, Error, Gpu};
use gpu_core::Arg;
use std::ffi::c_void;
use std::marker::PhantomData;

mod sealed {
    pub trait Sealed {}
}

/// A number that is the same bytes on the host and the device, and for which all bytes 0 is a value.
pub trait Element: Copy + sealed::Sealed + 'static {}

macro_rules! elements {
    ($($ty:ident)*) => {$(
        impl sealed::Sealed for $ty {}
        impl Element for $ty {}
    )*};
}

elements!(u8 i8 u16 i16 u32 i32 u64 i64 f32 f64);

fn bytes<T>(length: usize) -> Result<usize, Error> {
    length.checked_mul(std::mem::size_of::<T>()).ok_or(Error::TooLarge)
}

/// Numbers in the device's memory, which only the driver's copies and kernels reach.
pub struct Buffer<'g, T: Element> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) address: Address,
    length: usize,
    element: PhantomData<T>,
}

impl<T: Element> Buffer<'_, T> {
    /// What a kernel gets for a pointer to the first number.
    pub fn arg(&self) -> Arg {
        Arg::U64(self.address)
    }

    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    pub(crate) fn matching(&self, length: usize) -> Result<usize, Error> {
        if length != self.length {
            return Err(Error::Lengths { buffer: self.length, slice: length });
        }
        bytes::<T>(length)
    }

    pub fn write(&self, numbers: &[T]) -> Result<(), Error> {
        let size = self.matching(numbers.len())?;
        self.gpu.enter()?;
        if size == 0 {
            return Ok(());
        }
        // SAFETY: the slice and the buffer both have `size` bytes.
        let code = unsafe { (self.gpu.api.copy_to_device)(self.address, numbers.as_ptr().cast(), size) };
        result("cuMemcpyHtoD_v2", code)
    }

    pub fn read(&self, numbers: &mut [T]) -> Result<(), Error> {
        let size = self.matching(numbers.len())?;
        self.gpu.enter()?;
        if size == 0 {
            return Ok(());
        }
        // SAFETY: the slice and the buffer both have `size` bytes, and any bytes are numbers.
        let code = unsafe { (self.gpu.api.copy_to_host)(numbers.as_mut_ptr().cast(), self.address, size) };
        result("cuMemcpyDtoH_v2", code)
    }
}

impl<T: Element> Drop for Buffer<'_, T> {
    fn drop(&mut self) {
        if self.address != 0 && self.gpu.enter().is_ok() {
            // SAFETY: the address is from `cuMemAlloc_v2`, and is freed once.
            unsafe { (self.gpu.api.memory_free)(self.address) };
        }
    }
}

/// Numbers in pages of the host that the system doesn't move, so the device can copy them by itself.
pub struct Pinned<'g, T: Element> {
    pub(crate) gpu: &'g Gpu,
    start: *mut T,
    length: usize,
}

impl<T: Element> std::ops::Deref for Pinned<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        if self.length == 0 {
            return &[];
        }
        // SAFETY: the driver gave `length` numbers there, zeroed by `pinned`, which live as long as `self`.
        unsafe { std::slice::from_raw_parts(self.start, self.length) }
    }
}

impl<T: Element> std::ops::DerefMut for Pinned<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.length == 0 {
            return &mut [];
        }
        // SAFETY: as above, and `self` is borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.start, self.length) }
    }
}

impl<T: Element> Drop for Pinned<'_, T> {
    fn drop(&mut self) {
        if !self.start.is_null() && self.gpu.enter().is_ok() {
            // SAFETY: the pointer is from `cuMemHostAlloc`, and is freed once.
            unsafe { (self.gpu.api.host_free)(self.start.cast()) };
        }
    }
}

impl Gpu {
    /// So many numbers in the device's memory, all 0.
    pub fn buffer<T: Element>(&self, length: usize) -> Result<Buffer<'_, T>, Error> {
        let size = bytes::<T>(length)?;
        self.enter()?;
        let mut address = 0;
        // The driver refuses to allocate nothing.
        if size > 0 {
            // SAFETY: the pointer leads to an address.
            result("cuMemAlloc_v2", unsafe { (self.api.memory_allocate)(&mut address, size) })?;
        }
        let buffer = Buffer { gpu: self, address, length, element: PhantomData };
        let zeros = vec![0u8; size.min(1 << 20)];
        let mut at = 0;
        while at < size {
            let part = zeros.len().min(size - at);
            // SAFETY: `part` bytes from `at` are within the buffer and the zeros.
            let code = unsafe { (self.api.copy_to_device)(address + at as u64, zeros.as_ptr().cast(), part) };
            result("cuMemcpyHtoD_v2", code)?;
            at += part;
        }
        Ok(buffer)
    }

    /// A buffer with a copy of these numbers.
    pub fn buffer_from<T: Element>(&self, numbers: &[T]) -> Result<Buffer<'_, T>, Error> {
        let buffer = self.buffer(numbers.len())?;
        buffer.write(numbers)?;
        Ok(buffer)
    }

    /// So many numbers in pinned memory of the host, all 0.
    pub fn pinned<T: Element>(&self, length: usize) -> Result<Pinned<'_, T>, Error> {
        let size = bytes::<T>(length)?;
        self.enter()?;
        let mut start: *mut c_void = std::ptr::null_mut();
        if size > 0 {
            // SAFETY: the pointer leads to a pointer.
            result("cuMemHostAlloc", unsafe { (self.api.host_allocate)(&mut start, size, 0) })?;
            // SAFETY: the driver gave `size` bytes there.
            unsafe { std::ptr::write_bytes(start.cast::<u8>(), 0, size) };
        }
        Ok(Pinned { gpu: self, start: start.cast(), length })
    }
}

/// CUDA Managed (Unified) Memory accessible by both CPU and GPU without explicit copies.
/// Particularly effective on integrated-memory platforms such as NVIDIA Jetson AGX Orin (`sm_87`).
pub struct Managed<'g, T: Element> {
    gpu: &'g Gpu,
    address: Address,
    length: usize,
    element: PhantomData<T>,
}

impl<T: Element> Managed<'_, T> {
    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// As an argument to a kernel, where it is a pointer to the shared allocation.
    pub fn arg(&self) -> Arg {
        Arg::U64(self.address)
    }
}

impl<T: Element> Deref for Managed<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        if self.length == 0 {
            return &[];
        }
        // SAFETY: `address` is a host-accessible unified allocation of `length` initialized `T`s.
        unsafe { std::slice::from_raw_parts(self.address as *const T, self.length) }
    }
}

impl<T: Element> DerefMut for Managed<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.length == 0 {
            return &mut [];
        }
        // SAFETY: `&mut self` grants exclusive access to the unified allocation.
        unsafe { std::slice::from_raw_parts_mut(self.address as *mut T, self.length) }
    }
}

impl<T: Element> Drop for Managed<'_, T> {
    fn drop(&mut self) {
        if self.address != 0 && self.gpu.enter().is_ok() {
            // SAFETY: `address` came from `cuMemAllocManaged` and is freed once.
            unsafe { (self.gpu.api.memory_free)(self.address) };
        }
    }
}

impl Gpu {
    /// Allocates `length` zero-initialized elements in CUDA Managed (Unified) Memory.
    pub fn managed<T: Element>(&self, length: usize) -> Result<Managed<'_, T>, Error> {
        let size = bytes::<T>(length)?;
        let managed_api = self.api.managed.as_ref().ok_or(Error::OldDriver("cuMemAllocManaged"))?;
        self.enter()?;
        let mut address: Address = 0;
        if size > 0 {
            // SAFETY: `address` is a valid out-pointer and `CU_MEM_ATTACH_GLOBAL` makes it host+GPU accessible.
            result("cuMemAllocManaged", unsafe {
                (managed_api.memory_alloc_managed)(&mut address, size, driver::CU_MEM_ATTACH_GLOBAL)
            })?;
            // SAFETY: unified memory of `size` bytes is host-writable immediately after allocation.
            unsafe { std::ptr::write_bytes(address as *mut u8, 0, size) };
        }
        Ok(Managed { gpu: self, address, length, element: PhantomData })
    }

    /// Allocates unified memory initialized with `numbers`.
    pub fn managed_from<T: Element>(&self, numbers: &[T]) -> Result<Managed<'_, T>, Error> {
        let mut buf = self.managed(numbers.len())?;
        buf.copy_from_slice(numbers);
        Ok(buf)
    }
}
