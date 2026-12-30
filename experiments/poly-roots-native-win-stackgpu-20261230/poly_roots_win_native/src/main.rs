// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

//! 100% Native Windows Pure-Rattle CPU + NVIDIA GPU (`stack/gpu` `nvcuda.dll`)
//! complex polynomial root solver and certificate verifier.
//!
//! Zero Python required at runtime:
//! - CPU solver & arbitrary-precision fallback run in pure `#![dialect(Rattle)]`
//!   (`poly_roots_core`).
//! - Bounded exact 62-bit contour winding, 124-bit determinant sign,
//!   zero-exclusion, and Horner evaluation run directly on NVIDIA GPU through
//!   Rattle's own `stack/gpu` (`LoadLibraryExW("nvcuda.dll", SYSTEM32)`) loading
//!   PTX emitted by `cargo-rattle.exe ptx --target sm_75`.
//! - Fail-closed automatic CPU fallback handles both out-of-domain (>62-bit)
//!   edges (`STATUS_FALLBACK_CPU = 2`) and GPU-less Windows machines
//!   (`gpu::Error::NoDriver` / `CUDA_ERROR_NO_DEVICE`).

use gpu::Gpu;
use gpu_core::{Arg, Launch};
use poly_roots_core::{
    dispatch_solve, dispatch_verify, prepare_verify_for_gpu, ray_cli, run_core_self_test,
};
use std::io::{Read, Write};
use std::process::ExitCode;

const MAX_COORD_ABS: i64 = 4611686018427387903i64; // 2^62 - 1
const MAX_HORNER_ABS: i64 = 1073741824i64; // 2^30

const STATUS_OK: u32 = 1;
const STATUS_FALLBACK_CPU: u32 = 2;
const STATUS_ZERO_NOT_EXCLUDED: u32 = 3;
const STATUS_INVALID: u32 = 4;

fn read_input(path: &str) -> Result<Vec<u8>, String> {
    if path == "-" {
        let mut buf = Vec::new();
        std::io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| format!("stdin read failed: {e}"))?;
        Ok(buf)
    } else {
        std::fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))
    }
}

fn default_ptx_path() -> String {
    if let Ok(p) = std::env::var("POLY_ROOTS_PTX") {
        if !p.is_empty() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join("poly_roots_win_gpu.ptx");
            if beside.exists() {
                return beside.to_string_lossy().into_owned();
            }
        }
    }
    String::from("poly_roots_win_gpu.ptx")
}

// =========================================================================
// Exact i128 CPU reference oracle (matches proved_win_core & GPU kernel 1:1)
// =========================================================================

fn sign_i128(v: i128) -> u32 {
    if v < 0 {
        1
    } else if v > 0 {
        2
    } else {
        0
    }
}

fn sign_order_rank(s: u32) -> u32 {
    match s {
        1 => 0,
        0 => 1,
        _ => 2,
    }
}

fn oracle_edge(x0: i64, y0: i64, x1: i64, y1: i64, flags: u32) -> (u32, u32, u32) {
    let s_re_lo = flags & 3;
    let s_re_hi = (flags >> 2) & 3;
    let s_im_lo = (flags >> 4) & 3;
    let s_im_hi = (flags >> 6) & 3;
    let host_ok = (flags >> 8) & 1;

    if s_re_lo > 2
        || s_re_hi > 2
        || s_im_lo > 2
        || s_im_hi > 2
        || sign_order_rank(s_re_lo) > sign_order_rank(s_re_hi)
        || sign_order_rank(s_im_lo) > sign_order_rank(s_im_hi)
    {
        return (0, 0, STATUS_INVALID);
    }

    let in_dom = |v: i64| v >= -MAX_COORD_ABS && v <= MAX_COORD_ABS;
    if host_ok == 0 || !in_dom(x0) || !in_dom(y0) || !in_dom(x1) || !in_dom(y1) {
        return (0, 0, STATUS_FALLBACK_CPU);
    }

    let excl = s_re_lo == 2 || s_re_hi == 1 || s_im_lo == 2 || s_im_hi == 1;
    if !excl || (x0 == 0 && y0 == 0) || (x1 == 0 && y1 == 0) {
        return (0, 0, STATUS_ZERO_NOT_EXCLUDED);
    }

    let sy0 = sign_i128(y0 as i128);
    let sy1 = sign_i128(y1 as i128);
    let det_val = (x0 as i128) * (y1 as i128) - (y0 as i128) * (x1 as i128);
    let det = sign_i128(det_val);
    let code = if sy0 <= 1 && sy1 == 2 && det == 2 {
        1
    } else if sy0 == 2 && sy1 <= 1 && det == 1 {
        2
    } else {
        0
    };
    (code, det, STATUS_OK)
}

fn oracle_horner(c_re: &[i64], c_im: &[i64], zr: i64, zi: i64) -> (i64, i64, u32) {
    let in_dom = |v: i64| v >= -MAX_HORNER_ABS && v <= MAX_HORNER_ABS;
    if c_re.is_empty() {
        return (0, 0, STATUS_OK);
    }
    if !in_dom(zr) || !in_dom(zi) {
        return (0, 0, STATUS_FALLBACK_CPU);
    }
    let mut ar: i64 = 0;
    let mut ai: i64 = 0;
    for k in (0..c_re.len()).rev() {
        let cr = c_re[k];
        let ci = c_im[k];
        if !in_dom(cr) || !in_dom(ci) || !in_dom(ar) || !in_dom(ai) {
            return (0, 0, STATUS_FALLBACK_CPU);
        }
        let pr = (ar as i128) * (zr as i128) - (ai as i128) * (zi as i128);
        let pi = (ar as i128) * (zi as i128) + (ai as i128) * (zr as i128);
        ar = (pr + cr as i128) as i64;
        ai = (pi + ci as i128) as i64;
    }
    (ar, ai, STATUS_OK)
}

// =========================================================================
// Native Windows `stack/gpu` (nvcuda.dll) certificate verifier with CPU fallback
// =========================================================================

fn run_gpu_edges(
    gpu: &Gpu,
    ptx: &str,
    x0: &[i64],
    y0: &[i64],
    x1: &[i64],
    y1: &[i64],
    flags: &[u32],
) -> Result<(Vec<u32>, Vec<u32>, Vec<u32>, f32), gpu::Error> {
    let n = x0.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new(), 0.0));
    }
    let module = gpu.load(ptx)?;
    let d_x0 = gpu.buffer_from(x0)?;
    let d_y0 = gpu.buffer_from(y0)?;
    let d_x1 = gpu.buffer_from(x1)?;
    let d_y1 = gpu.buffer_from(y1)?;
    let d_flags = gpu.buffer_from(flags)?;
    let d_code = gpu.buffer::<u32>(n)?;
    let d_det = gpu.buffer::<u32>(n)?;
    let d_status = gpu.buffer::<u32>(n)?;

    let stream = gpu.stream()?;
    let ev0 = gpu.event()?;
    let ev1 = gpu.event()?;
    let launch = Launch::over(n as u32, 256).expect("non-empty launch");
    let args = [
        d_x0.arg(),
        d_y0.arg(),
        d_x1.arg(),
        d_y1.arg(),
        d_flags.arg(),
        d_code.arg(),
        d_det.arg(),
        d_status.arg(),
        Arg::U32(n as u32),
    ];

    stream.record(&ev0)?;
    stream.scope(|scope| {
        // SAFETY: every device buffer has exact length `n` matching `poly_win_edge_winding`
        // PTX signature (verified by `gpu_core::check` before cuLaunchKernel) and outlives scope.
        unsafe { scope.launch(&module, "poly_win_edge_winding", &launch, &args) }
    })?;
    stream.record(&ev1)?;
    ev1.synchronize()?;
    let ms = ev1.since(&ev0)?;

    let mut out_code = vec![0u32; n];
    let mut out_det = vec![0u32; n];
    let mut out_status = vec![0u32; n];
    d_code.read(&mut out_code)?;
    d_det.read(&mut out_det)?;
    d_status.read(&mut out_status)?;
    Ok((out_code, out_det, out_status, ms))
}

fn cmd_verify_gpu(input_bytes: &[u8], ptx_path: &str, force_cpu: bool) -> ExitCode {
    let prep = prepare_verify_for_gpu(input_bytes);
    if !prep.algebra_ok {
        println!(
            "{{\"verified\":false,\"mode\":\"algebra_rejected\",\"total_contours\":0,\"total_edges\":0}}"
        );
        return ExitCode::from(1);
    }
    if prep.total_contours == 0 {
        println!(
            "{{\"verified\":true,\"mode\":\"constant_zero_roots\",\"total_contours\":0,\"total_edges\":0,\"gpu_ok_edges\":0,\"cpu_fallback_edges\":0,\"gpu_kernel_ms\":0.0}}"
        );
        return ExitCode::SUCCESS;
    }

    let n_edges = prep.edges.len();
    let mut x0 = Vec::with_capacity(n_edges);
    let mut y0 = Vec::with_capacity(n_edges);
    let mut x1 = Vec::with_capacity(n_edges);
    let mut y1 = Vec::with_capacity(n_edges);
    let mut flags = Vec::with_capacity(n_edges);
    for e in &prep.edges {
        x0.push(e.x0);
        y0.push(e.y0);
        x1.push(e.x1);
        y1.push(e.y1);
        flags.push(e.box_flags);
    }

    // Attempt native Windows `stack/gpu` (nvcuda.dll) unless `--cpu` or no GPU driver.
    let gpu_attempt = if force_cpu {
        Err(String::from("forced_cpu"))
    } else {
        match (Gpu::new(0), std::fs::read_to_string(ptx_path)) {
            (Ok(gpu), Ok(ptx)) => {
                let dev_name = gpu.name().unwrap_or_else(|_| String::from("NVIDIA GPU"));
                match run_gpu_edges(&gpu, &ptx, &x0, &y0, &x1, &y1, &flags) {
                    Ok((codes, _dets, statuses, ms)) => Ok((dev_name, codes, statuses, ms)),
                    Err(e) => Err(format!("gpu_launch_error:{e}")),
                }
            }
            (Err(e), _) => Err(format!("gpu_unavailable:{e}")),
            (_, Err(e)) => Err(format!("ptx_unreadable:{e}")),
        }
    };

    let (mode, gpu_name, gpu_codes, gpu_statuses, gpu_ms) = match gpu_attempt {
        Ok((name, codes, statuses, ms)) => ("stack_gpu_hybrid", name, Some(codes), Some(statuses), ms),
        Err(reason) => {
            // Graceful exact arbitrary-precision CPU fallback (e.g. GPU-less Windows PC or --cpu).
            let (rc, _) = dispatch_verify(input_bytes);
            let ok = rc == 0;
            println!(
                "{{\"verified\":{ok},\"mode\":\"cpu_fallback\",\"fallback_reason\":\"{reason}\",\"total_contours\":{},\"total_edges\":{n_edges},\"gpu_ok_edges\":0,\"cpu_fallback_edges\":{n_edges},\"gpu_kernel_ms\":0.0}}",
                prep.total_contours
            );
            return if ok { ExitCode::SUCCESS } else { ExitCode::from(1) };
        }
    };

    let codes = gpu_codes.unwrap();
    let statuses = gpu_statuses.unwrap();
    let mut contour_up = vec![0u64; prep.total_contours];
    let mut contour_down = vec![0u64; prep.total_contours];
    let mut contour_used_fallback = vec![false; prep.total_contours];
    let mut gpu_ok_edges: usize = 0;
    let mut cpu_fallback_edges: usize = 0;
    let mut zero_fail_edges: usize = 0;
    let mut invalid_edges: usize = 0;

    for (idx, e) in prep.edges.iter().enumerate() {
        let st = statuses[idx];
        let cidx = e.contour_idx;
        if st == STATUS_OK {
            gpu_ok_edges += 1;
            let c = codes[idx];
            if c == 1 {
                contour_up[cidx] += 1;
            } else if c == 2 {
                contour_down[cidx] += 1;
            }
        } else if st == STATUS_FALLBACK_CPU {
            cpu_fallback_edges += 1;
            contour_used_fallback[cidx] = true;
            // Exact arbitrary-precision bigint CPU fallback for this edge!
            let (excl, code) = if !e.host_domain_ok {
                (e.cpu_fallback_excl, e.cpu_fallback_code)
            } else {
                // Unexpected GPU fallback on host_domain_ok edge: verify via exact i128 oracle.
                let (oc, _, ost) = oracle_edge(e.x0, e.y0, e.x1, e.y1, e.box_flags);
                (if ost == STATUS_OK { 1 } else { 0 }, oc)
            };
            if excl != 1 {
                zero_fail_edges += 1;
            } else if code == 1 {
                contour_up[cidx] += 1;
            } else if code == 2 {
                contour_down[cidx] += 1;
            }
        } else if st == STATUS_ZERO_NOT_EXCLUDED {
            zero_fail_edges += 1;
        } else {
            invalid_edges += 1;
        }
    }

    let mut all_winding_one = zero_fail_edges == 0 && invalid_edges == 0;
    let mut gpu_only_contours: usize = 0;
    let mut cpu_fallback_contours: usize = 0;
    for cidx in 0..prep.total_contours {
        if contour_used_fallback[cidx] {
            cpu_fallback_contours += 1;
        } else {
            gpu_only_contours += 1;
        }
        if contour_up[cidx] != contour_down[cidx] + 1 {
            all_winding_one = false;
        }
    }

    println!(
        "{{\"verified\":{all_winding_one},\"mode\":\"{mode}\",\"gpu\":\"{gpu_name}\",\"total_contours\":{},\"gpu_verified_contours\":{gpu_only_contours},\"cpu_fallback_contours\":{cpu_fallback_contours},\"total_edges\":{n_edges},\"gpu_ok_edges\":{gpu_ok_edges},\"cpu_fallback_edges\":{cpu_fallback_edges},\"zero_fail_edges\":{zero_fail_edges},\"invalid_edges\":{invalid_edges},\"gpu_kernel_ms\":{gpu_ms:.4}}}",
        prep.total_contours
    );
    if all_winding_one {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

// =========================================================================
// Native Windows `stack/gpu` full self-test + 100k benchmark + live GPU mutants
// (ZERO Python required!)
// =========================================================================

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn next_i64_range(&mut self, max_abs: i64) -> i64 {
        let span = (max_abs as u128) * 2 + 1;
        let r = ((self.next() as u128) % span) as i128 - (max_abs as i128);
        r as i64
    }
}

fn pack_flags(re_lo: u32, re_hi: u32, im_lo: u32, im_hi: u32, host_ok: u32) -> u32 {
    (re_lo & 3) | ((re_hi & 3) << 2) | ((im_lo & 3) << 4) | ((im_hi & 3) << 6) | ((host_ok & 1) << 8)
}

fn cmd_gpu_selftest(ptx_path: &str) -> ExitCode {
    let ptx = match std::fs::read_to_string(ptx_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("gpu-selftest: failed to read PTX {ptx_path}: {e}");
            return ExitCode::from(2);
        }
    };
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("gpu-selftest: no NVIDIA GPU available via nvcuda.dll: {e}");
            return ExitCode::from(3);
        }
    };
    let dev_name = gpu.name().unwrap_or_else(|_| String::from("NVIDIA GPU"));

    // --- Suite 1: Adversarial 124-bit determinant + domain + zero-excl + geometry loops ---
    let mut rng = Lcg(0x2026_1230_5343_4147u64);
    let mut x0 = Vec::new();
    let mut y0 = Vec::new();
    let mut x1 = Vec::new();
    let mut y1 = Vec::new();
    let mut flags = Vec::new();

    // Known geometric loops around origin: +1 (CCW), -1 (CW), +2 (double CCW), 0 (shifted off origin)
    let ok_pos = pack_flags(2, 2, 0, 0, 1);
    let ok_neg = pack_flags(1, 1, 0, 0, 1);
    let ok_im_pos = pack_flags(0, 0, 2, 2, 1);
    let ok_im_neg = pack_flags(0, 0, 1, 1, 1);
    let push_e = |x0: &mut Vec<i64>, y0: &mut Vec<i64>, x1: &mut Vec<i64>, y1: &mut Vec<i64>, fl: &mut Vec<u32>, a: (i64, i64), b: (i64, i64), f: u32| {
        x0.push(a.0); y0.push(a.1); x1.push(b.0); y1.push(b.1); fl.push(f);
    };
    // Loop 0 (+1 CCW square)
    push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (1, -1), (1, 1), ok_pos);
    push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (1, 1), (-1, 1), ok_im_pos);
    push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (-1, 1), (-1, -1), ok_neg);
    push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (-1, -1), (1, -1), ok_im_neg);
    // Loop 1 (-1 CW square)
    push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (1, 1), (1, -1), ok_pos);
    push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (1, -1), (-1, -1), ok_im_neg);
    push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (-1, -1), (-1, 1), ok_neg);
    push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (-1, 1), (1, 1), ok_im_pos);
    // Loop 2 (+2 double CCW)
    for _ in 0..2 {
        push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (2, -2), (2, 2), ok_pos);
        push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (2, 2), (-2, 2), ok_im_pos);
        push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (-2, 2), (-2, -2), ok_neg);
        push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (-2, -2), (2, -2), ok_im_neg);
    }
    // Loop 3 (0 winding shifted right)
    push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (5, -1), (5, 1), ok_pos);
    push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (5, 1), (2, 1), ok_pos);
    push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (2, 1), (2, -1), ok_pos);
    push_e(&mut x0, &mut y0, &mut x1, &mut y1, &mut flags, (2, -1), (5, -1), ok_pos);

    // Extreme 124-bit cross-product cancellation & boundary overflow cases
    let m = MAX_COORD_ABS;
    let specials: [(i64, i64, i64, i64, u32); 12] = [
        (m, -1, m, 1, ok_pos),
        (m, m - 1, m - 1, m, ok_pos),
        (m - 1, m, m, m - 1, ok_pos),
        (m, -m, m, m, ok_pos),
        (-m, -m, m, m - 1, ok_neg),
        (m + 1, 1, 1, 1, ok_pos),              // 63-bit overflow -> FALLBACK_CPU
        (1, -(m + 1), 1, 1, ok_pos),           // negative 63-bit overflow -> FALLBACK_CPU
        (i64::MIN, 1, 1, 1, ok_pos),           // i64::MIN -> FALLBACK_CPU
        (1, 2, 3, 4, pack_flags(2, 2, 0, 0, 0)), // host_domain_ok=0 -> FALLBACK_CPU
        (1, -1, 1, 1, pack_flags(1, 2, 1, 2, 1)), // zero inside box -> ZERO_NOT_EXCLUDED
        (0, 0, 1, 1, ok_pos),                  // endpoint at origin -> ZERO_NOT_EXCLUDED
        (1, 1, 2, 2, pack_flags(2, 1, 0, 0, 1)), // inverted re bounds (pos > neg) -> INVALID
    ];
    for (a, b, c, d, f) in specials {
        x0.push(a); y0.push(b); x1.push(c); y1.push(d); flags.push(f);
    }

    // 16,000 randomized adversarial edges across full 62-bit, overflow, zero, and invalid domains
    for i in 0..16_000usize {
        let mode = i % 16;
        if mode == 0 {
            // Near 62-bit extreme
            let a = rng.next_i64_range(m);
            let b = rng.next_i64_range(m);
            let c = rng.next_i64_range(m);
            let d = rng.next_i64_range(m);
            x0.push(a); y0.push(b); x1.push(c); y1.push(d); flags.push(ok_pos);
        } else if mode == 1 {
            // Overflow > 2^62 - 1
            let ov = m + 1 + (rng.next() % 1_000_000) as i64;
            x0.push(if i % 32 == 1 { ov } else { -ov });
            y0.push(1); x1.push(2); y1.push(3); flags.push(ok_pos);
        } else if mode == 2 {
            // Zero-not-excluded box
            x0.push(1); y0.push(-1); x1.push(1); y1.push(1);
            flags.push(pack_flags(1, 2, 1, 2, 1));
        } else if mode == 3 {
            // Invalid sign code 3
            x0.push(1); y0.push(1); x1.push(2); y1.push(2);
            flags.push(pack_flags(3, 2, 0, 0, 1));
        } else {
            let a = rng.next_i64_range(1_000_000_000);
            let b = rng.next_i64_range(1_000_000_000);
            let c = rng.next_i64_range(1_000_000_000);
            let d = rng.next_i64_range(1_000_000_000);
            let f = [ok_pos, ok_neg, ok_im_pos, ok_im_neg][i % 4];
            x0.push(a); y0.push(b); x1.push(c); y1.push(d); flags.push(f);
        }
    }

    let (g_code, g_det, g_stat, suite1_ms) = match run_gpu_edges(&gpu, &ptx, &x0, &y0, &x1, &y1, &flags) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("gpu-selftest suite1 launch failed: {e}");
            return ExitCode::from(4);
        }
    };

    let mut suite1_mismatches = 0usize;
    let mut cnt_ok = 0usize;
    let mut cnt_fb = 0usize;
    let mut cnt_zero = 0usize;
    let mut cnt_inv = 0usize;
    for i in 0..x0.len() {
        let (ec, ed, es) = oracle_edge(x0[i], y0[i], x1[i], y1[i], flags[i]);
        if g_code[i] != ec || g_det[i] != ed || g_stat[i] != es {
            suite1_mismatches += 1;
        }
        match g_stat[i] {
            STATUS_OK => cnt_ok += 1,
            STATUS_FALLBACK_CPU => cnt_fb += 1,
            STATUS_ZERO_NOT_EXCLUDED => cnt_zero += 1,
            STATUS_INVALID => cnt_inv += 1,
            _ => suite1_mismatches += 1,
        }
    }
    let loop_wind = |start: usize, len: usize| -> i32 {
        let mut w = 0i32;
        for i in start..(start + len) {
            if g_code[i] == 1 { w += 1; } else if g_code[i] == 2 { w -= 1; }
        }
        w
    };
    let winds = [loop_wind(0, 4), loop_wind(4, 4), loop_wind(8, 8), loop_wind(16, 4)];
    let geom_ok = winds == [1, -1, 2, 0];

    // --- Suite 2: Bounded Gaussian Horner kernel + overflow fallback (5,000 pts) ---
    let c_re: Vec<i64> = vec![7, -3, 2, 1, -1, 1];
    let c_im: Vec<i64> = vec![-2, 5, 0, -4, 3, 0];
    let n_pts = 5_000usize;
    let mut z_re = Vec::with_capacity(n_pts);
    let mut z_im = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        if i % 5 == 0 {
            // Small points guaranteed in 2^30 Horner domain
            z_re.push(rng.next_i64_range(30));
            z_im.push(rng.next_i64_range(30));
        } else {
            // Larger points that trigger exact STATUS_FALLBACK_CPU mid-Horner or at input
            z_re.push(rng.next_i64_range(50_000));
            z_im.push(rng.next_i64_range(50_000));
        }
    }
    let module = gpu.load(&ptx).expect("reload ptx");
    let d_cre = gpu.buffer_from(&c_re).expect("buf");
    let d_cim = gpu.buffer_from(&c_im).expect("buf");
    let d_zre = gpu.buffer_from(&z_re).expect("buf");
    let d_zim = gpu.buffer_from(&z_im).expect("buf");
    let d_ore = gpu.buffer::<i64>(n_pts).expect("buf");
    let d_oim = gpu.buffer::<i64>(n_pts).expect("buf");
    let d_ost = gpu.buffer::<u32>(n_pts).expect("buf");
    let stream = gpu.stream().expect("stream");
    let h0 = gpu.event().expect("ev");
    let h1 = gpu.event().expect("ev");
    let h_launch = Launch::over(n_pts as u32, 256).expect("launch");
    let h_args = [
        d_cre.arg(),
        d_cim.arg(),
        Arg::U32(c_re.len() as u32),
        d_zre.arg(),
        d_zim.arg(),
        d_ore.arg(),
        d_oim.arg(),
        d_ost.arg(),
        Arg::U32(n_pts as u32),
    ];
    stream.record(&h0).expect("rec");
    stream
        .scope(|scope| {
            // SAFETY: buffers match poly_win_horner_eval signature and outlive scope.
            unsafe { scope.launch(&module, "poly_win_horner_eval", &h_launch, &h_args) }
        })
        .expect("horner launch");
    stream.record(&h1).expect("rec");
    h1.synchronize().expect("sync");
    let suite2_ms = h1.since(&h0).expect("elapsed");
    let mut o_re = vec![0i64; n_pts];
    let mut o_im = vec![0i64; n_pts];
    let mut o_st = vec![0u32; n_pts];
    d_ore.read(&mut o_re).expect("read");
    d_oim.read(&mut o_im).expect("read");
    d_ost.read(&mut o_st).expect("read");

    let mut suite2_mismatches = 0usize;
    let mut h_ok = 0usize;
    let mut h_fb = 0usize;
    for i in 0..n_pts {
        let (er, ei, es) = oracle_horner(&c_re, &c_im, z_re[i], z_im[i]);
        if o_re[i] != er || o_im[i] != ei || o_st[i] != es {
            suite2_mismatches += 1;
        }
        if o_st[i] == STATUS_OK {
            h_ok += 1;
        } else if o_st[i] == STATUS_FALLBACK_CPU {
            h_fb += 1;
        }
    }

    // --- Suite 3: 100,000-edge RTX 2060 stack/gpu CUDA-Event throughput benchmark ---
    let n_bench = 100_000usize;
    let bx0: Vec<i64> = (0..n_bench).map(|i| ((i % 97) as i64) + 1).collect();
    let by0: Vec<i64> = (0..n_bench).map(|i| if i % 2 == 0 { -1 } else { 1 }).collect();
    let bx1: Vec<i64> = (0..n_bench).map(|i| ((i % 89) as i64) + 1).collect();
    let by1: Vec<i64> = (0..n_bench).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect();
    let bfl: Vec<u32> = vec![ok_pos; n_bench];

    let d_bx0 = gpu.buffer_from(&bx0).expect("b");
    let d_by0 = gpu.buffer_from(&by0).expect("b");
    let d_bx1 = gpu.buffer_from(&bx1).expect("b");
    let d_by1 = gpu.buffer_from(&by1).expect("b");
    let d_bfl = gpu.buffer_from(&bfl).expect("b");
    let d_bc = gpu.buffer::<u32>(n_bench).expect("b");
    let d_bd = gpu.buffer::<u32>(n_bench).expect("b");
    let d_bs = gpu.buffer::<u32>(n_bench).expect("b");
    let b_launch = Launch::over(n_bench as u32, 256).expect("l");
    let b_args = [
        d_bx0.arg(), d_by0.arg(), d_bx1.arg(), d_by1.arg(), d_bfl.arg(),
        d_bc.arg(), d_bd.arg(), d_bs.arg(), Arg::U32(n_bench as u32),
    ];
    let mut trial_ms = [0.0f32; 5];
    for t in &mut trial_ms {
        let e0 = gpu.event().expect("e");
        let e1 = gpu.event().expect("e");
        stream.record(&e0).expect("r");
        stream
            .scope(|scope| unsafe { scope.launch(&module, "poly_win_edge_winding", &b_launch, &b_args) })
            .expect("launch");
        stream.record(&e1).expect("r");
        e1.synchronize().expect("sync");
        *t = e1.since(&e0).expect("ms");
    }
    trial_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_ms = trial_ms[2];
    let edges_per_sec = if med_ms > 0.0 {
        (n_bench as f64) / ((med_ms as f64) / 1000.0)
    } else {
        0.0
    };

    // --- Suite 4: Live RTX 2060 negative GPU mutation controls ---
    // M1: flip edge 0 of +1 CCW loop -> winding must drop from 1 to -1 (caught!)
    let mut mx0 = vec![1i64, 1, -1, -1];
    let mut my0 = vec![-1i64, 1, 1, -1];
    let mut mx1 = vec![1i64, -1, -1, 1];
    let mut my1 = vec![1i64, 1, -1, -1];
    let mfl = vec![ok_pos, ok_im_pos, ok_neg, ok_im_neg];
    std::mem::swap(&mut mx0[0], &mut mx1[0]);
    std::mem::swap(&mut my0[0], &mut my1[0]);
    let (mc1, _, ms1, _) = run_gpu_edges(&gpu, &ptx, &mx0, &my0, &mx1, &my1, &mfl).expect("m1");
    let w_mut: i32 = mc1.iter().map(|&c| if c == 1 { 1 } else if c == 2 { -1 } else { 0 }).sum();
    let m1_caught = ms1.iter().all(|&s| s == STATUS_OK) && w_mut != 1;

    // M2: zero-containing box on edge -> STATUS_ZERO_NOT_EXCLUDED (3)
    let (_, _, ms2, _) = run_gpu_edges(&gpu, &ptx, &[1], &[-1], &[1], &[1], &[pack_flags(1, 2, 1, 2, 1)]).expect("m2");
    let m2_caught = ms2[0] == STATUS_ZERO_NOT_EXCLUDED;

    // M3: 63-bit coordinate 2^62 with host_domain_ok=1 -> GPU itself refuses with STATUS_FALLBACK_CPU (2)
    let (_, _, ms3, _) = run_gpu_edges(&gpu, &ptx, &[MAX_COORD_ABS + 1], &[-1], &[1], &[1], &[ok_pos]).expect("m3");
    let m3_caught = ms3[0] == STATUS_FALLBACK_CPU;

    let all_pass = suite1_mismatches == 0
        && geom_ok
        && suite2_mismatches == 0
        && m1_caught
        && m2_caught
        && m3_caught;

    println!(
        "{{\"status\":\"{}\",\"gpu\":\"{dev_name}\",\"driver\":\"stack/gpu LoadLibraryExW(nvcuda.dll, SYSTEM32)\",\"suite1\":{{\"edges\":{},\"mismatches\":{suite1_mismatches},\"ok\":{cnt_ok},\"fallback_cpu\":{cnt_fb},\"zero_not_excluded\":{cnt_zero},\"invalid\":{cnt_inv},\"geom_windings\":[{},{},{},{}],\"gpu_kernel_ms\":{suite1_ms:.4}}},\"suite2_horner\":{{\"points\":{n_pts},\"mismatches\":{suite2_mismatches},\"ok\":{h_ok},\"fallback_cpu\":{h_fb},\"gpu_kernel_ms\":{suite2_ms:.4}}},\"suite3_100k\":{{\"edges\":{n_bench},\"median_gpu_kernel_ms\":{med_ms:.4},\"edges_per_sec\":{edges_per_sec:.0}}},\"suite4_live_mutants\":{{\"m1_flipped_edge_caught\":{m1_caught},\"m2_zero_box_caught\":{m2_caught},\"m3_63bit_overflow_caught\":{m3_caught}}}}}",
        if all_pass { "PASS" } else { "FAIL" },
        x0.len(),
        winds[0],
        winds[1],
        winds[2],
        winds[3]
    );
    if all_pass {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(|s| s.as_str()) else {
        eprintln!("usage: poly_roots_win_native solve <file|-> | verify <file|-> | verify-gpu <file|-> [--ptx FILE] [--cpu] | gpu-selftest [--ptx FILE] | ray <y0> <y1> <det> | self-test");
        return ExitCode::from(2);
    };

    match cmd {
        "self-test" => {
            let rc = run_core_self_test();
            if rc == 0 {
                println!("{{\"self_test\":\"passed\"}}");
            }
            ExitCode::from(rc)
        }
        "ray" => {
            if args.len() != 4 {
                return ExitCode::from(4);
            }
            let parse_u = |s: &str| match s {
                "0" => 0u64,
                "1" => 1u64,
                "2" => 2u64,
                _ => 4u64,
            };
            let code = ray_cli(parse_u(&args[1]), parse_u(&args[2]), parse_u(&args[3]));
            ExitCode::from(code as u8)
        }
        "solve" => {
            let Some(path) = args.get(1) else {
                return ExitCode::from(2);
            };
            let Ok(bytes) = read_input(path) else {
                return ExitCode::from(2);
            };
            let (rc, out) = dispatch_solve(&bytes);
            if std::io::stdout().write_all(out.as_bytes()).is_err() {
                return ExitCode::from(2);
            }
            ExitCode::from(rc)
        }
        "verify" => {
            let Some(path) = args.get(1) else {
                return ExitCode::from(2);
            };
            let Ok(bytes) = read_input(path) else {
                return ExitCode::from(2);
            };
            let (rc, out) = dispatch_verify(&bytes);
            if std::io::stdout().write_all(out.as_bytes()).is_err() {
                return ExitCode::from(2);
            }
            ExitCode::from(rc)
        }
        "verify-gpu" => {
            let Some(path) = args.get(1) else {
                return ExitCode::from(2);
            };
            let mut ptx = default_ptx_path();
            let mut force_cpu = false;
            let mut i = 2usize;
            while i < args.len() {
                if args[i] == "--cpu" {
                    force_cpu = true;
                    i += 1;
                } else if args[i] == "--ptx" && i + 1 < args.len() {
                    ptx = args[i + 1].clone();
                    i += 2;
                } else {
                    eprintln!("unknown option: {}", args[i]);
                    return ExitCode::from(2);
                }
            }
            let Ok(bytes) = read_input(path) else {
                return ExitCode::from(2);
            };
            cmd_verify_gpu(&bytes, &ptx, force_cpu)
        }
        "gpu-selftest" => {
            let mut ptx = default_ptx_path();
            if args.len() == 3 && args[1] == "--ptx" {
                ptx = args[2].clone();
            } else if args.len() != 1 {
                eprintln!("usage: poly_roots_win_native gpu-selftest [--ptx FILE]");
                return ExitCode::from(2);
            }
            cmd_gpu_selftest(&ptx)
        }
        _ => {
            eprintln!("unknown subcommand: {cmd}");
            ExitCode::from(2)
        }
    }
}
