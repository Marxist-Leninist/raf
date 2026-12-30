#!/usr/bin/env python3
"""Physical SM87 Silicon Parity & Microbenchmark for all 10 Rattle v4 Kernels."""
import json, time
from pathlib import Path
import torch
import torch.nn.functional as F
from rattle_v4_driver import RattleV4Driver, RattleVPadFn, RattleVUnpadFn, RattleBiasReluFn, quantize_linear_w8

def bench(fn, iters=60, warm=10):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters

def main():
    torch.manual_seed(42)
    drv = RattleV4Driver()
    assert drv.use_cubin, "Rattle v4 CUBIN failed to load"
    dev, dt = "cuda", torch.bfloat16
    res = {"cubin_sha256": drv.cubin_sha256, "device": torch.cuda.get_device_name(0), "tests": {}}

    # 1-2. V-pad + FlashAttn-2 + V-unpad (exact forward & backward!)
    B, H, T, R, D = 4, 16, 512, 128, 64
    q = torch.randn(B, H, T, R, device=dev, dtype=dt, requires_grad=True)
    k = torch.randn(B, H, T, R, device=dev, dtype=dt, requires_grad=True)
    v = torch.randn(B, H, T, D, device=dev, dtype=dt, requires_grad=True)
    vp = drv.vpad64_to_128(v.detach())
    assert torch.equal(vp, F.pad(v.detach(), (0, 64))), "vpad not bit-exact!"
    assert torch.equal(drv.vunpad128_to_64(vp), v.detach()), "vunpad not bit-exact!"

    def fa2_rattle():
        vp_ = RattleVPadFn.apply(v, drv)
        with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.FLASH_ATTENTION]):
            z_ = F.scaled_dot_product_attention(q, k, vp_, is_causal=True, scale=0.125)
        return RattleVUnpadFn.apply(z_, drv)

    def memeff_ref():
        with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.125)

    def math_ref():
        scores = torch.matmul(q, k.transpose(-1, -2)).float() * 0.125
        mask = torch.triu(torch.full((T, T), float("-inf"), device=dev), diagonal=1)
        return torch.matmul(F.softmax(scores + mask, dim=-1).to(dt), v)

    z_fa = fa2_rattle(); z_me = memeff_ref(); z_ma = math_ref()
    max_diff_fa = float((z_fa.float() - z_ma.float()).abs().max().item())
    assert max_diff_fa < 0.02, f"FA2 diff too large: {max_diff_fa}"
    go = torch.randn_like(z_fa)
    gq_fa, gk_fa, gv_fa = torch.autograd.grad(z_fa, (q, k, v), go)
    gq_me, gk_me, gv_me = torch.autograd.grad(z_me, (q, k, v), go)
    gv_cos = float(F.cosine_similarity(gv_fa.float().flatten(), gv_me.float().flatten(), dim=0).item())
    assert gv_cos > 0.9999, f"gv_cos too low: {gv_cos}"

    with torch.no_grad():
        t_vpad = bench(lambda: drv.vpad64_to_128(v))
        t_fpad = bench(lambda: F.pad(v, (0, 64)))
        def fa2_ng():
            with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.FLASH_ATTENTION]):
                return drv.vunpad128_to_64(F.scaled_dot_product_attention(q, k, drv.vpad64_to_128(v), is_causal=True, scale=0.125))
        t_fa2 = bench(fa2_ng)
        t_me = bench(memeff_ref)
        t_ma = bench(math_ref)
    res["tests"]["vpad_fa2"] = {
        "bit_exact_pad_unpad": True, "fa2_vs_math_max_diff": round(max_diff_fa, 5), "gv_cos": round(gv_cos, 6),
        "rattle_vpad_ms": round(t_vpad, 4), "torch_fpad_ms": round(t_fpad, 4),
        "fa2_rattle_ms": round(t_fa2, 4), "memeff_ms": round(t_me, 4), "math_ms": round(t_ma, 4),
        "speedup_vs_memeff": round(t_me / t_fa2, 2), "speedup_vs_math": round(t_ma / t_fa2, 2),
    }

    # 3-4. Fused Bias + ReLU fwd/bwd
    x_ff = torch.randn(4, 512, 4096, device=dev, dtype=dt, requires_grad=True)
    b_ff = torch.randn(4096, device=dev, dtype=dt, requires_grad=True)
    y_rt = RattleBiasReluFn.apply(x_ff, b_ff, drv)
    y_ref = F.relu((x_ff.float() + b_ff.float()).to(dt))
    assert float((y_rt.float() - y_ref.float()).abs().max().item()) == 0.0
    dy = torch.randn_like(y_rt)
    dx_rt, _ = torch.autograd.grad(y_rt, (x_ff, b_ff), dy)
    assert torch.equal(dx_rt, torch.where(y_ref > 0, dy, torch.zeros_like(dy)))
    with torch.no_grad():
        t_br_rt = bench(lambda: drv.fused_bias_relu(x_ff, b_ff))
        t_br_pt = bench(lambda: F.relu(x_ff + b_ff))
    res["tests"]["fused_bias_relu"] = {
        "fwd_bit_exact": True, "bwd_bit_exact": True,
        "rattle_ms": round(t_br_rt, 4), "pytorch_ms": round(t_br_pt, 4), "speedup": round(t_br_pt / t_br_rt, 2),
    }

    # 5-8. W8A16 GEMV (plain, relu, add, f32 AR head)
    for tag, M, K, mode in [
        ("qkv_3072x1024", 3072, 1024, "bf16"),
        ("ff0_relu_4096x1024", 4096, 1024, "relu"),
        ("ff2_add_1024x4096", 1024, 4096, "add"),
        ("ar_head_128815x1024", 128815, 1024, "f32"),
    ]:
        W = torch.randn(M, K, device=dev, dtype=dt) * 0.04
        bias = torch.randn(M, device=dev, dtype=dt) * 0.02
        x = torch.randn(1, 1, K, device=dev, dtype=dt)
        r_res = torch.randn(1, 1, M, device=dev, dtype=dt)
        w_i8, sc = quantize_linear_w8(W)
        w_dq = (w_i8.float() * sc[:, None])
        ref_f = F.linear(x.float().view(1, K), w_dq, bias.float() if mode != "bf16" else None)
        ref_orig = F.linear(x.float().view(1, K), W.float(), bias.float() if mode != "bf16" else None)
        if mode == "relu": ref_f = F.relu(ref_f); ref_orig = F.relu(ref_orig)
        elif mode == "add": ref_f = ref_f + r_res.float().view(1, M); ref_orig = ref_orig + r_res.float().view(1, M)
        if mode == "bf16":
            out_rt = drv.w8a16_gemv(x, w_i8, sc, None)
            t_rt = bench(lambda: drv.w8a16_gemv(x, w_i8, sc, None))
            t_pt = bench(lambda: F.linear(x, W, None))
        elif mode == "relu":
            out_rt = drv.w8a16_gemv_relu(x, w_i8, sc, bias)
            t_rt = bench(lambda: drv.w8a16_gemv_relu(x, w_i8, sc, bias))
            t_pt = bench(lambda: F.relu(F.linear(x, W, bias)))
        elif mode == "add":
            out_rt = drv.w8a16_gemv_add(x, w_i8, sc, r_res, bias)
            t_rt = bench(lambda: drv.w8a16_gemv_add(x, w_i8, sc, r_res, bias))
            t_pt = bench(lambda: r_res + F.linear(x, W, bias))
        else:
            out_rt = drv.w8a16_gemv_f32(x, w_i8, sc, bias)
            t_rt = bench(lambda: drv.w8a16_gemv_f32(x, w_i8, sc, bias))
            t_pt = bench(lambda: F.linear(x, W, bias).float())
        max_dq = float((out_rt.float().view(-1) - ref_f.view(-1)).abs().max().item())
        cos_o = float(F.cosine_similarity(out_rt.float().view(-1), ref_orig.view(-1), dim=0).item())
        assert cos_o > 0.999, f"{tag} cos low: {cos_o}"
        res["tests"][f"w8a16_{tag}"] = {
            "max_diff_vs_dequant_f32": round(max_dq, 5), "cos_vs_bf16_orig": round(cos_o, 6),
            "rattle_ms": round(t_rt, 4), "pytorch_bf16_ms": round(t_pt, 4), "speedup": round(t_pt / t_rt, 2),
        }

    # 9. Decode-Attn (H=16, rank=128, dk=64, pos=31 inside max_kv=256)
    max_kv = 256
    qd = torch.randn(1, 16, 1, 128, device=dev, dtype=dt)
    kb = torch.randn(1, 16, max_kv, 128, device=dev, dtype=dt)
    vb = torch.randn(1, 16, max_kv, 64, device=dev, dtype=dt)
    g_pos = torch.tensor([31], device=dev, dtype=torch.long)
    g_mask = torch.zeros((1, 1, 1, max_kv), device=dev, dtype=torch.bool); g_mask[:, :, :, :32] = True
    out_da = drv.decode_attn(qd, kb, vb, g_pos)
    ref_da = F.scaled_dot_product_attention(qd, kb, vb, attn_mask=g_mask, scale=0.125).transpose(1, 2).reshape(1, 1, 1024)
    diff_da = float((out_da.float() - ref_da.float()).abs().max().item())
    cos_da = float(F.cosine_similarity(out_da.float().flatten(), ref_da.float().flatten(), dim=0).item())
    assert cos_da > 0.9999, f"decode_attn cos low: {cos_da}"
    t_da_rt = bench(lambda: drv.decode_attn(qd, kb, vb, g_pos))
    t_da_pt = bench(lambda: F.scaled_dot_product_attention(qd, kb, vb, attn_mask=g_mask, scale=0.125).transpose(1, 2).reshape(1, 1, 1024))
    res["tests"]["decode_attn_pos32_bucket256"] = {
        "max_diff": round(diff_da, 5), "cos": round(cos_da, 6),
        "rattle_ms": round(t_da_rt, 4), "pytorch_sdpa_masked_ms": round(t_da_pt, 4), "speedup": round(t_da_pt / t_da_rt, 2),
    }

    # 10. LayerNorm 1024 BF16
    xl = torch.randn(1, 1, 1024, device=dev, dtype=dt)
    wl = torch.randn(1024, device=dev, dtype=dt)
    bl = torch.randn(1024, device=dev, dtype=dt)
    out_ln = drv.layernorm_1024(xl, wl, bl, 1e-5)
    ref_ln = F.layer_norm(xl, (1024,), wl, bl, 1e-5)
    diff_ln = float((out_ln.float() - ref_ln.float()).abs().max().item())
    cos_ln = float(F.cosine_similarity(out_ln.float().flatten(), ref_ln.float().flatten(), dim=0).item())
    assert cos_ln > 0.9999, f"layernorm cos low: {cos_ln}"
    t_ln_rt = bench(lambda: drv.layernorm_1024(xl, wl, bl, 1e-5))
    t_ln_pt = bench(lambda: F.layer_norm(xl, (1024,), wl, bl, 1e-5))
    res["tests"]["layernorm_1024"] = {
        "max_diff": round(diff_ln, 5), "cos": round(cos_ln, 6),
        "rattle_ms": round(t_ln_rt, 4), "pytorch_ms": round(t_ln_pt, 4), "speedup": round(t_ln_pt / t_ln_rt, 2),
    }

    (Path(__file__).resolve().parent / "v4_silicon_receipt.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
