#!/usr/bin/env python3
"""Lean read-only GPU anatomy of recurrent-depth gamma=0.06 collapse (~2.5 GiB RAM, ~25s)."""
import math, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain")
SMART_DIR = ROOT / "agy_smartfast_v42_20261231"
V3_DIR = ROOT / "rattle_train_v3_20261230"
FAST2_DIR = V3_DIR / "standby-fast2-4612d47ef568c85eef"
for p in (SMART_DIR, V3_DIR, FAST2_DIR, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bench_v3 import warmstart
from gpu_v3 import Attention, Driver, load_v4_driver
from ordered_v3 import OrderedStream
from state_v3 import P, Stream, v2
from rattle_loopgain_driver import RattleLoopGainDriver
from smartfast_v42 import (
    PRELUDE_N, CORE_N, SmartMixedStream,
    run_stack_v4, _coda_v4, chunked_nll_nograd, loopgain_fast_microbatch,
)

def rms(x): return float(x.float().pow(2).mean().sqrt().item())
def cos(a, b):
    af, bf = a.float().flatten(), b.float().flatten()
    return float((af @ bf) / (af.norm() * bf.norm() + 1e-12))

def main():
    t0 = time.monotonic()
    model = warmstart()
    drv = Driver()
    drv_v4, vpad_fn, vunpad_fn = load_v4_driver()
    drv_lg = RattleLoopGainDriver(next(FAST2_DIR.rglob("*.cubin")))
    att = Attention(drv, drv_v4=drv_v4, vpad_fn=vpad_fn, vunpad_fn=vunpad_fn)
    att.mode = "rattle_v4"
    v2._block_forward_bf16_fast = att

    from safetensors.torch import load_file
    sd = {}
    for sf in sorted((ROOT / "best_merged_hf").glob("*.safetensors")):
        sd.update(load_file(str(sf), device="cpu"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    del sd
    print(f"[LEAN DIAG] Loaded best_merged_hf in {time.monotonic()-t0:.1f}s missing={len(missing)} unexp={len(unexpected)}", flush=True)

    lr = model.loop_retrofit
    val = v2.build_or_load_disjoint_val(model.encode_str, model.eos_id, 512, P / "val_cache")
    base_stream = OrderedStream(Stream())
    base_stream.select({"order": "packed"}, 13200)
    mixed = SmartMixedStream(base_stream, SMART_DIR, smart_seqs_per_step=2, asst_weight=1.35)
    batches, scales, _ = mixed.fetch_micro4(13201)
    train_base = batches[3].to(model.dev)
    val_fw = val["val_fineweb_edu"][:8].to(model.dev)
    val_fm = val["val_finemath"][:8].to(model.dev)

    print("\n=== 1. HIDDEN-STATE NORM / COSINE / NLL(h_cur vs h_raw) ===", flush=True)
    for label, blk in [("val_fw(8)", val_fw), ("val_fm(8)", val_fm), ("train_base(4)", train_base)]:
        xi, yt = blk[:, :-1], blk[:, 1:]
        with torch.no_grad():
            h_pre = run_stack_v4(model, model.core.emb(xi).to(torch.bfloat16), 0, PRELUDE_N, drv_v4)
            h_k1 = run_stack_v4(model, h_pre, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4)
            h_cur = h_k1
            n1 = float(chunked_nll_nograd(model, _coda_v4(model, h_cur, drv_v4), yt).mean())
            print(f"[{label}] rms(h_pre)={rms(h_pre):.4f} rms(h_k1)={rms(h_k1):.4f} NLL(K1)={n1:.5f}", flush=True)
            prev_d = None
            for k in range(2, 7):
                s = k - 2
                b = float(torch.sigmoid(lr.mix_logit[s]))
                g = float(torch.tanh(lr.gamma_logit[s]))
                c = lr.loop_cond_up(F.silu(lr.loop_embed[s]))
                hr = lr.ln_rec(h_cur.float())
                xin = (h_pre.float() * (1.0 - b) + hr * b + c.float()).to(torch.bfloat16)
                hn = run_stack_v4(model, xin, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4)
                d = hn.float() - h_cur.float()
                h_next = (h_cur.float() + g * d).to(torch.bfloat16)
                n_raw = float(chunked_nll_nograd(model, _coda_v4(model, hn, drv_v4), yt).mean())
                n_cur = float(chunked_nll_nograd(model, _coda_v4(model, h_next, drv_v4), yt).mean())
                dc = cos(d, prev_d) if prev_d is not None else 1.0
                print(f"  K{k}(b={b:.3f},g={g:.4f}): rms_rec={rms(hr):.3f} rms_c={rms(c):.4f} rms_xin={rms(xin):.3f} rms_hn={rms(hn):.3f} rms_d={rms(d):.3f} cos_nh={cos(hn,h_cur):.4f} cos_dd={dc:.4f} | cur={n_cur:.5f}({n_cur-n1:+.5f}) raw={n_raw:.5f}({n_raw-n1:+.5f})", flush=True)
                prev_d = d
                h_cur = h_next

    print("\n=== 2. EXACT GRADIENT DECOMPOSITION dL/d(gamma_logit[0..4]) & dL/d(mix_logit[0..4]) ===", flush=True)
    for label, blk, sc in [("train_base(4)", train_base, scales[3].to(model.dev)), ("val_fw(4)", val_fw[:4], torch.ones((4,513), device=model.dev))]:
        print(f"--- {label} ---", flush=True)
        for cname, km, bw, lm, lraw, ulg in [
            ("K2_CE_only",     2, 2, 0.0,  0.0,  False),
            ("K2_live_mono",   2, 2, 0.55, 0.0,  True),
            ("K4_CE_trunc2",   4, 2, 0.0,  0.0,  False),
            ("K4_CE_full",     4, 0, 0.0,  0.0,  False),
            ("K4_live_lg",     4, 2, 0.55, 0.20, True),
            ("K4_live_nolg",   4, 2, 0.55, 0.20, False),
            ("K6_CE_trunc2",   6, 2, 0.0,  0.0,  False),
            ("K6_CE_full",     6, 0, 0.0,  0.0,  False),
            ("K6_live_lg",     6, 2, 0.55, 0.20, True),
        ]:
            model.zero_grad(set_to_none=True)
            loss, _ = loopgain_fast_microbatch(
                model, blk, sc, drv_v4, k_max=km, lambda_mono=lm, lambda_raw=lraw,
                mono_margin=0.03, include_raw=(km >= 4 and lraw > 0.0), raw_rows=1, ref_rows=2,
                bptt_window=bw, direct_grad_scale=0.25, use_bias_relu=True,
                drv_lg=(drv_lg if ulg else None), gamma_min=0.06, gamma_max=0.65,
            )
            loss.backward()
            gg = lr.gamma_logit.grad[:5].float().tolist() if lr.gamma_logit.grad is not None else [0]*5
            gm = lr.mix_logit.grad[:5].float().tolist() if lr.mix_logit.grad is not None else [0]*5
            print(f"  {cname:14s}: dG={[round(x,6) for x in gg]} | dB={[round(x,6) for x in gm]}", flush=True)

    print("\n=== 3. ZERO-SHOT (gamma, ln_rec_scale, beta) SWEEP ON VAL_FW(8) + VAL_FM(8) ===", flush=True)
    og, ob, olw = lr.gamma_logit.data.clone(), lr.mix_logit.data.clone(), lr.ln_rec.weight.data.clone()
    with torch.no_grad():
        for g_val in [0.06, 0.12, 0.20, 0.35, 0.50, 1.0]:
            for ln_mult, b_override in [(1.0, None), (2.5, None), (4.0, None), (4.0, 0.50)]:
                lr.ln_rec.weight.data.copy_(olw * ln_mult)
                res_s = {}
                for tag, blk in [("fw", val_fw), ("fm", val_fm)]:
                    xi, yt = blk[:, :-1], blk[:, 1:]
                    h_pre = run_stack_v4(model, model.core.emb(xi).to(torch.bfloat16), 0, PRELUDE_N, drv_v4)
                    h_cur = run_stack_v4(model, h_pre, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4)
                    n1 = float(chunked_nll_nograd(model, _coda_v4(model, h_cur, drv_v4), yt).mean())
                    for k in range(2, 7):
                        s = k - 2
                        b = b_override if b_override is not None else float(torch.sigmoid(ob[s]))
                        c = lr.loop_cond_up(F.silu(lr.loop_embed[s]))
                        hr = lr.ln_rec(h_cur.float())
                        xin = (h_pre.float() * (1.0 - b) + hr * b + c.float()).to(torch.bfloat16)
                        hn = run_stack_v4(model, xin, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4)
                        h_cur = (h_cur.float() + g_val * (hn.float() - h_cur.float())).to(torch.bfloat16)
                        if k == 4: n4 = float(chunked_nll_nograd(model, _coda_v4(model, h_cur, drv_v4), yt).mean())
                        if k == 6: n6 = float(chunked_nll_nograd(model, _coda_v4(model, h_cur, drv_v4), yt).mean())
                    res_s[tag] = (n1, n4, n6)
                fw1, fw4, fw6 = res_s["fw"]; fm1, fm4, fm6 = res_s["fm"]
                btag = f"b={b_override}" if b_override else "b=orig"
                print(f"  g={g_val:4.2f} ln*{ln_mult:.1f} {btag:6s}: fw(d4={fw4-fw1:+.4f}, d6={fw6-fw1:+.4f}) fm(d4={fm4-fm1:+.4f}, d6={fm6-fm1:+.4f})", flush=True)
    lr.gamma_logit.data.copy_(og); lr.mix_logit.data.copy_(ob); lr.ln_rec.weight.data.copy_(olw)
    print(f"[LEAN DIAG DONE in {time.monotonic()-t0:.1f}s]", flush=True)

if __name__ == "__main__":
    main()
