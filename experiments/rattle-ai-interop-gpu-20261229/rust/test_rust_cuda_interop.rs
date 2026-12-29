// Copyright 2026 Open Rattle / ScAGI contributors — SPDX-License-Identifier: Apache-2.0
// Pure Rust native client calling librattle_ai_interop.so + Jetson SM87 CUDA (ZERO Python!)
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;

#[repr(C)]
#[derive(Clone, Copy)]
struct DLDevice { device_type: i32, device_id: i32 }

#[repr(C)]
#[derive(Clone, Copy)]
struct DLDataType { code: u8, bits: u8, lanes: u16 }

#[repr(C)]
struct DLTensor {
    data: *mut c_void,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
#[derive(Default)]
struct RafTensorInfo {
    base_addr: u64, numel: u64, byte_span: u64, elem_bytes: u32,
    device_type: i32, device_id: i32, dtype_code: u8, dtype_bits: u8,
    aligned_16b: u8, contiguous: u8,
}

#[link(name = "rattle_ai_interop")]
extern "C" {
    fn raf_abi_dltensor_size() -> u64;
    fn raf_dl_validate_tensor(t: *const DLTensor, out: *mut RafTensorInfo) -> i32;
    fn raf_cuda_load_cubin_verified(path: *const c_char, sha: *const c_char, out_mod: *mut *mut c_void) -> i32;
    fn raf_cuda_unload_cubin(m: *mut c_void);
    fn raf_cuda_launch_count(m: *const c_void) -> u64;
    fn raf_cuda_launch_dblock_mix_f32(
        m: *mut c_void, h_pre: *const DLTensor, h_rec: *const DLTensor,
        eps: *const DLTensor, cond: *const DLTensor, out: *const DLTensor,
        alpha: f32, sigma: f32, stream: *mut c_void,
    ) -> i32;
}

#[link(name = "cuda")]
extern "C" {
    fn cuInit(flags: c_uint) -> c_int;
    fn cuDeviceGet(dev: *mut c_int, ordinal: c_int) -> c_int;
    fn cuDevicePrimaryCtxRetain(ctx: *mut *mut c_void, dev: c_int) -> c_int;
    fn cuCtxSetCurrent(ctx: *mut c_void) -> c_int;
    fn cuMemAlloc_v2(dptr: *mut u64, bytesize: usize) -> c_int;
    fn cuMemFree_v2(dptr: u64) -> c_int;
    fn cuMemcpyHtoD_v2(dst: u64, src: *const c_void, bytesize: usize) -> c_int;
    fn cuMemcpyDtoH_v2(dst: *mut c_void, src: u64, bytesize: usize) -> c_int;
    fn cuCtxSynchronize() -> c_int;
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(args.len() >= 3, "usage: test_rust_cuda_interop <cubin> <sha256>");
    unsafe {
        assert_eq!(raf_abi_dltensor_size() as usize, std::mem::size_of::<DLTensor>(), "Rust DLTensor ABI mismatch!");

        // 1. Validate Rust-owned CPU slice as DLPack tensor
        let mut cpu_buf = vec![1.0f32; 256];
        let mut cpu_sh = [16i64, 16i64];
        let cpu_t = DLTensor {
            data: cpu_buf.as_mut_ptr() as *mut c_void,
            device: DLDevice { device_type: 1, device_id: 0 },
            ndim: 2, dtype: DLDataType { code: 2, bits: 32, lanes: 1 },
            shape: cpu_sh.as_mut_ptr(), strides: ptr::null_mut(), byte_offset: 0,
        };
        let mut info = RafTensorInfo::default();
        assert_eq!(raf_dl_validate_tensor(&cpu_t, &mut info), 0);
        assert_eq!(info.numel, 256);

        // 2. Real CUDA SM87 execution from Rust
        assert_eq!(cuInit(0), 0);
        let mut dev: c_int = 0;
        assert_eq!(cuDeviceGet(&mut dev, 0), 0);
        let mut ctx: *mut c_void = ptr::null_mut();
        assert_eq!(cuDevicePrimaryCtxRetain(&mut ctx, dev), 0);
        assert_eq!(cuCtxSetCurrent(ctx), 0);

        let c_path = CString::new(args[1].as_str()).unwrap();
        let c_sha = CString::new(args[2].as_str()).unwrap();
        let c_bad = CString::new("deadbeef".repeat(8)).unwrap();
        let mut bad_mod: *mut c_void = ptr::null_mut();
        assert_eq!(raf_cuda_load_cubin_verified(c_path.as_ptr(), c_bad.as_ptr(), &mut bad_mod), 12);

        let mut cmod: *mut c_void = ptr::null_mut();
        assert_eq!(raf_cuda_load_cubin_verified(c_path.as_ptr(), c_sha.as_ptr(), &mut cmod), 0);

        const D: usize = 64;
        const N: usize = 2048;
        let h_pre: Vec<f32> = (0..N).map(|i| (i as f32 * 0.011).sin()).collect();
        let h_rec: Vec<f32> = (0..N).map(|i| (i as f32 * 0.019).cos()).collect();
        let h_eps: Vec<f32> = (0..N).map(|i| 0.1 * (i as f32 * 0.023).sin()).collect();
        let h_cond: Vec<f32> = (0..D).map(|j| 0.02 * (j as f32 - 32.0)).collect();
        let mut h_out = vec![0.0f32; N];

        let (mut dp, mut dr, mut de, mut dc, mut dout) = (0u64, 0u64, 0u64, 0u64, 0u64);
        assert_eq!(cuMemAlloc_v2(&mut dp, N * 4), 0);
        assert_eq!(cuMemAlloc_v2(&mut dr, N * 4), 0);
        assert_eq!(cuMemAlloc_v2(&mut de, N * 4), 0);
        assert_eq!(cuMemAlloc_v2(&mut dc, D * 4), 0);
        assert_eq!(cuMemAlloc_v2(&mut dout, N * 4), 0);
        assert_eq!(cuMemcpyHtoD_v2(dp, h_pre.as_ptr() as *const c_void, N * 4), 0);
        assert_eq!(cuMemcpyHtoD_v2(dr, h_rec.as_ptr() as *const c_void, N * 4), 0);
        assert_eq!(cuMemcpyHtoD_v2(de, h_eps.as_ptr() as *const c_void, N * 4), 0);
        assert_eq!(cuMemcpyHtoD_v2(dc, h_cond.as_ptr() as *const c_void, D * 4), 0);

        let mut sh2 = [(N / D) as i64, D as i64];
        let mut sh1 = [D as i64];
        let mk = |p: u64, nd: i32, sh: *mut i64, off: u64| DLTensor {
            data: p as usize as *mut c_void,
            device: DLDevice { device_type: 2, device_id: 0 },
            ndim: nd, dtype: DLDataType { code: 2, bits: 32, lanes: 1 },
            shape: sh, strides: ptr::null_mut(), byte_offset: off,
        };
        let t_pre = mk(dp, 2, sh2.as_mut_ptr(), 0);
        let t_rec = mk(dr, 2, sh2.as_mut_ptr(), 0);
        let t_eps = mk(de, 2, sh2.as_mut_ptr(), 0);
        let t_cond = mk(dc, 1, sh1.as_mut_ptr(), 0);
        let t_out = mk(dout, 2, sh2.as_mut_ptr(), 0);

        let alpha = 0.41f32;
        let sigma = 0.09f32;
        // Negative guards: CPU tensor rejected (6), alias rejected (10)
        assert_eq!(raf_cuda_launch_dblock_mix_f32(cmod, &cpu_t, &t_rec, &t_eps, &t_cond, &t_out, alpha, sigma, ptr::null_mut()), 6);
        assert_eq!(raf_cuda_launch_dblock_mix_f32(cmod, &t_pre, &t_rec, &t_eps, &t_cond, &t_pre, alpha, sigma, ptr::null_mut()), 10);

        // Positive launch!
        assert_eq!(raf_cuda_launch_dblock_mix_f32(cmod, &t_pre, &t_rec, &t_eps, &t_cond, &t_out, alpha, sigma, ptr::null_mut()), 0);
        assert_eq!(cuCtxSynchronize(), 0);
        assert_eq!(cuMemcpyDtoH_v2(h_out.as_mut_ptr() as *mut c_void, dout, N * 4), 0);

        let mut max_diff = 0.0f64;
        for i in 0..N {
            let rf = ((1.0 - alpha) as f64) * (h_pre[i] as f64)
                   + (alpha as f64) * (h_rec[i] as f64)
                   + (sigma as f64) * (h_eps[i] as f64)
                   + (h_cond[i % D] as f64);
            let d = ((h_out[i] as f64) - rf).abs();
            if d > max_diff { max_diff = d; }
        }
        assert!(max_diff < 1e-6, "Rust GPU parity failed: {}", max_diff);
        let launches = raf_cuda_launch_count(cmod);

        cuMemFree_v2(dp); cuMemFree_v2(dr); cuMemFree_v2(de); cuMemFree_v2(dc); cuMemFree_v2(dout);
        raf_cuda_unload_cubin(cmod);
        println!("{{\"ok\": true, \"lang\": \"Rust\", \"dblock_f32_max_diff\": {:.3e}, \"negative_guards\": \"3/3\", \"cuda_launches\": {}}}", max_diff, launches);
    }
}
