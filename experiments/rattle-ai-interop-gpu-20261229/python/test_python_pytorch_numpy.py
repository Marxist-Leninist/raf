#!/usr/bin/env python3
"""Physical Jetson Orin SM87 qualification of Python + PyTorch + NumPy zero-copy DLPack interop."""
import ctypes
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from rattle_ai import DLTensor, DLDevice, DLDataType, RattleAIError, RattleAIInterop

LIB = ROOT / "c_abi" / "librattle_ai_interop.so"
CUBIN = ROOT / "cubin" / "rattle_sm87_v2_dblock.sm87.cubin"
CUBIN_SHA = (ROOT / "cubin" / "rattle_sm87_v2_dblock.sm87.cubin.sha256").read_text().strip().split()[0]


class RattleDLPackDBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_pre, h_rec, eps, cond, alpha_val: float, sigma_val: float, rt: RattleAIInterop):
        ctx.alpha = float(alpha_val)
        ctx.rt = rt
        out = torch.empty_like(h_pre)
        st = torch.cuda.current_stream().cuda_stream
        rt.dblock_mix_bf16(h_pre, h_rec, eps, cond, out, ctx.alpha, float(sigma_val), st)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        go = grad_out.contiguous()
        g_pre = torch.empty_like(go)
        g_rec = torch.empty_like(go)
        st = torch.cuda.current_stream().cuda_stream
        ctx.rt.dblock_bwd_bf16(go, g_pre, g_rec, ctx.alpha, st)
        g_cond = go.float().sum(dim=tuple(range(go.ndim - 1))).to(go.dtype)
        return g_pre, g_rec, None, g_cond, None, None, None


def main():
    assert torch.cuda.is_available(), "CUDA required on Jetson Orin"
    # Initialize CUDA context via PyTorch before loading CUBIN
    _ = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()

    # 0. Attestation test: bad SHA MUST fail-closed before CUDA load!
    bad_sha_rejected = False
    try:
        RattleAIInterop(LIB, CUBIN, "0" * 64)
    except RattleAIError as e:
        assert e.name == "RAF_ERR_CUBIN_HASH", f"Unexpected error: {e}"
        bad_sha_rejected = True
    assert bad_sha_rejected

    rt = RattleAIInterop(LIB, CUBIN, CUBIN_SHA)

    # 1. NumPy zero-copy __dlpack__ validation across dtypes
    np_results = {}
    for dt_name, dt in [("f32", np.float32), ("f16", np.float16), ("i8", np.int8), ("i64", np.int64)]:
        arr = np.arange(256, dtype=dt).reshape(16, 16)
        info = rt.validate(arr)
        assert info.device_type == 1 and info.numel == 256 and info.contiguous == 1
        np_results[dt_name] = {"numel": info.numel, "elem_bytes": info.elem_bytes, "aligned_16b": bool(info.aligned_16b)}

    # 2. PyTorch CUDA zero-copy DLPack forward + backward numerical parity (BF16x8, F32x4, GatedRes, LoopMix, Euler)
    torch.manual_seed(20261229)
    B, T, D = 2, 256, 1024
    alpha, beta, gamma, sigma, r = 0.37, 0.42, 0.65, 0.12, 0.28
    h_pre = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16)
    h_rec = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16)
    eps = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16)
    cond = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    out_bf16 = torch.empty_like(h_pre)
    st = torch.cuda.current_stream().cuda_stream

    rt.dblock_mix_bf16(h_pre, h_rec, eps, cond, out_bf16, alpha, sigma, st)
    torch.cuda.synchronize()
    ref_bf16 = ((1.0 - alpha) * h_pre.float() + alpha * h_rec.float() + sigma * eps.float() + cond.float()).to(torch.bfloat16)
    diff_dblock_bf16 = float((out_bf16.float() - ref_bf16.float()).abs().max().item())
    assert diff_dblock_bf16 <= 0.0625, f"BF16 diff too high: {diff_dblock_bf16}"

    # F32x4 exact parity
    hp32, hr32, ep32, cd32 = h_pre.float(), h_rec.float(), eps.float(), cond.float()
    out_f32 = torch.empty_like(hp32)
    rt.dblock_mix_f32(hp32, hr32, ep32, cd32, out_f32, alpha, sigma, st)
    torch.cuda.synchronize()
    ref_f32 = (1.0 - alpha) * hp32 + alpha * hr32 + sigma * ep32 + cd32
    diff_dblock_f32 = float((out_f32 - ref_f32).abs().max().item())
    assert diff_dblock_f32 < 2e-6, f"F32 diff too high: {diff_dblock_f32}"

    # Gated residual BF16x8
    out_gr = torch.empty_like(h_pre)
    rt.gated_residual_bf16(h_pre, h_rec, out_gr, gamma, st)
    torch.cuda.synchronize()
    ref_gr = (h_pre.float() + gamma * (h_rec.float() - h_pre.float())).to(torch.bfloat16)
    diff_gr = float((out_gr.float() - ref_gr.float()).abs().max().item())
    assert diff_gr <= 0.0625

    # Loop mix BF16x8
    out_lm = torch.empty_like(h_pre)
    rt.loop_mix_bf16(h_pre, h_rec, cond, out_lm, beta, st)
    torch.cuda.synchronize()
    ref_lm = ((1.0 - beta) * h_pre.float() + beta * h_rec.float() + cond.float()).to(torch.bfloat16)
    diff_lm = float((out_lm.float() - ref_lm.float()).abs().max().item())
    assert diff_lm <= 0.0625

    # Euler lerp F32x4
    out_eu = torch.empty_like(hp32)
    rt.euler_lerp_f32(hp32, hr32, out_eu, r, st)
    torch.cuda.synchronize()
    ref_eu = r * hp32 + (1.0 - r) * hr32
    diff_eu = float((out_eu - ref_eu).abs().max().item())
    assert diff_eu < 1e-6

    # Differentiable autograd.Function forward + backward parity
    p1 = h_pre.detach().clone().requires_grad_(True)
    r1 = h_rec.detach().clone().requires_grad_(True)
    c1 = cond.detach().clone().requires_grad_(True)
    y_rt = RattleDLPackDBlockFn.apply(p1, r1, eps, c1, alpha, sigma, rt)
    w_loss = torch.randn_like(y_rt)
    (y_rt.float() * w_loss.float()).sum().backward()

    p2 = h_pre.detach().clone().requires_grad_(True)
    r2 = h_rec.detach().clone().requires_grad_(True)
    c2 = cond.detach().clone().requires_grad_(True)
    y_ref = ((1.0 - alpha) * p2.float() + alpha * r2.float() + sigma * eps.float() + c2.float()).to(torch.bfloat16)
    (y_ref.float() * w_loss.float()).sum().backward()
    bwd_gpre_diff = float((p1.grad.float() - p2.grad.float()).abs().max().item())
    bwd_grec_diff = float((r1.grad.float() - r2.grad.float()).abs().max().item())
    assert bwd_gpre_diff <= 0.0625 and bwd_grec_diff <= 0.0625

    # 3. Adversarial negative guard tests (10/10 MUST fail-closed before touching GPU!)
    neg_cases = {}

    def expect_err(name, expected_err, fn):
        try:
            fn()
        except RattleAIError as e:
            assert e.name == expected_err, f"{name}: got {e.name}, want {expected_err}"
            neg_cases[name] = e.name
            return
        raise AssertionError(f"{name}: expected {expected_err} but succeeded!")

    # (1) Aliasing output == h_pre
    expect_err("alias_out_eq_hpre", "RAF_ERR_ALIAS_OVERLAP",
               lambda: rt.dblock_mix_bf16(h_pre, h_rec, eps, cond, h_pre, alpha, sigma, st))
    # (2) Partial slice alias overlapping h_pre
    big = torch.randn(2 * B * T * D, device="cuda", dtype=torch.bfloat16)
    s_in = big[: B * T * D].view(B, T, D)
    s_out_overlap = big[D : D + B * T * D].view(B, T, D)
    expect_err("alias_partial_slice", "RAF_ERR_ALIAS_OVERLAP",
               lambda: rt.dblock_mix_bf16(s_in, h_rec, eps, cond, s_out_overlap, alpha, sigma, st))
    # (3) Wrong dtype (float16 passed to bfloat16 kernel)
    expect_err("wrong_dtype_fp16", "RAF_ERR_DTYPE",
               lambda: rt.dblock_mix_bf16(h_pre.half(), h_rec.half(), eps.half(), cond.half(), out_bf16.half(), alpha, sigma, st))
    # (4) CPU NumPy array passed to CUDA kernel
    np_a = np.zeros((16, 64), dtype=np.float32)
    np_c = np.zeros((64,), dtype=np.float32)
    np_o = np.zeros((16, 64), dtype=np.float32)
    expect_err("cpu_numpy_to_cuda", "RAF_ERR_DEVICE",
               lambda: rt.dblock_mix_f32(np_a, np_a, np_a, np_c, np_o, alpha, sigma, 0))
    # (5) Unaligned vector length (numel=1025 not divisible by 8)
    u_in = torch.randn(1025, device="cuda", dtype=torch.bfloat16)
    u_out = torch.empty_like(u_in)
    expect_err("unaligned_numel_1025", "RAF_ERR_UNALIGNED_LEN",
               lambda: rt.gated_residual_bf16(u_in, u_in, u_out, gamma, st))
    # (6) Non-contiguous transposed tensor
    t_nc = h_pre.transpose(1, 2)
    expect_err("non_contiguous_view", "RAF_ERR_NON_CONTIGUOUS",
               lambda: rt.gated_residual_bf16(t_nc, h_rec, out_bf16, gamma, st))
    # (7) Shape mismatch
    small = torch.randn(B, T // 2, D, device="cuda", dtype=torch.bfloat16)
    expect_err("shape_mismatch", "RAF_ERR_SHAPE_MISMATCH",
               lambda: rt.gated_residual_bf16(h_pre, small, out_bf16, gamma, st))
    # (8) Broadcast dim does not divide numel (cond len 48, numel 1024)
    c_bad = torch.randn(48, device="cuda", dtype=torch.bfloat16)
    x_1k = torch.randn(1024, device="cuda", dtype=torch.bfloat16)
    o_1k = torch.empty_like(x_1k)
    expect_err("broadcast_dim_bad", "RAF_ERR_BROADCAST_DIM",
               lambda: rt.dblock_mix_bf16(x_1k, x_1k, x_1k, c_bad, o_1k, alpha, sigma, st))
    # (9) Misaligned byte_offset (+2 bytes -> violates 16-byte alignment!)
    shape1 = (ctypes.c_int64 * 1)(1024)
    bad_t = DLTensor(ctypes.c_void_p(h_pre.data_ptr()), DLDevice(2, 0), 1, DLDataType(4, 16, 1), shape1, None, 2)
    good_t = DLTensor(ctypes.c_void_p(out_bf16.data_ptr()), DLDevice(2, 0), 1, DLDataType(4, 16, 1), shape1, None, 0)
    rc_mis = rt.lib.raf_cuda_launch_gated_residual_bf16(
        rt._mod, ctypes.byref(bad_t), ctypes.byref(bad_t), ctypes.byref(good_t), ctypes.c_float(gamma), ctypes.c_void_p(st)
    )
    assert rt.lib.raf_status_str(rc_mis).decode() == "RAF_ERR_MISALIGNED_16B"
    neg_cases["misaligned_offset_2B"] = "RAF_ERR_MISALIGNED_16B"
    # (10) Bad CUBIN SHA-256 already checked above
    neg_cases["bad_cubin_sha256"] = "RAF_ERR_CUBIN_HASH"

    # Quick zero-copy C/DLPack overhead measurement (20 iters)
    for _ in range(5):
        rt.dblock_mix_bf16(h_pre, h_rec, eps, cond, out_bf16, alpha, sigma, st)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        rt.dblock_mix_bf16(h_pre, h_rec, eps, cond, out_bf16, alpha, sigma, st)
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    report = {
        "ok": True,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": torch.cuda.get_device_name(0),
        "numpy_dlpack_validated": np_results,
        "gpu_parity": {
            "dblock_mix_bf16_max_diff": round(diff_dblock_bf16, 6),
            "dblock_mix_f32_max_diff": float(f"{diff_dblock_f32:.3e}"),
            "gated_residual_bf16_max_diff": round(diff_gr, 6),
            "loop_mix_bf16_max_diff": round(diff_lm, 6),
            "euler_lerp_f32_max_diff": float(f"{diff_eu:.3e}"),
            "autograd_bwd_gpre_max_diff": round(bwd_gpre_diff, 6),
            "autograd_bwd_grec_max_diff": round(bwd_grec_diff, 6),
        },
        "dblock_bf16_dlpack_avg_ms_512k": round(dt_ms, 4),
        "negative_guards_rejected": neg_cases,
        "negative_guards_passed": f"{len(neg_cases)}/10",
        "total_c_abi_cuda_launches": rt.launch_count,
    }
    rt.close()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
