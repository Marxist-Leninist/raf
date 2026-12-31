#!/usr/bin/env python3
"""15-second verification of (a) 1D gamma landscape at ln*1.0 and (b) pure-CE vs token-hinge vs seq-mean-hinge dG/dB."""
import math, sys, time
from pathlib import Path
import torch, torch.nn.functional as F

ROOT = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain")
SMART_DIR = ROOT / "agy_smartfast_v42_20261231"
V3_DIR = ROOT / "rattle_train_v3_20261230"
FAST2_DIR = V3_DIR / "standby-fast2-4612d47ef568c85eef"
for p in (SMART_DIR, V3_DIR, FAST2_DIR, ROOT):
    if str(p) not in sys.path: sys.path.insert(0, str(p))

from bench_v3 import warmstart
from gpu_v3 import Attention, Driver, load_v4_driver
from ordered_v3 import OrderedStream
from state_v3 import P, Stream, v2
from smartfast_v42 import PRELUDE_N, CORE_N, SmartMixedStream, run_stack_v4, _coda_v4, chunked_nll_nograd, fused_ar_ce, loopgain_fast_microbatch

t0 = time.monotonic()
model = warmstart()
drv = Driver()
drv_v4, vpad_fn, vunpad_fn = load_v4_driver()
att = Attention(drv, drv_v4=drv_v4, vpad_fn=vpad_fn, vunpad_fn=vunpad_fn)
att.mode = "rattle_v4"
v2._block_forward_bf16_fast = att

from safetensors.torch import load_file
sd = {}
for sf in sorted((ROOT / "best_merged_hf").glob("*.safetensors")):
    sd.update(load_file(str(sf), device="cpu"))
model.load_state_dict(sd, strict=False); del sd
lr = model.loop_retrofit

val = v2.build_or_load_disjoint_val(model.encode_str, model.eos_id, 512, P / "val_cache")
val_fw = val["val_fineweb_edu"][:8].to(model.dev)
val_fm = val["val_finemath"][:8].to(model.dev)

print("=== A. 1D GAMMA SWEEP (zero weight change) ON VAL_FW(8) + VAL_FM(8) ===")
ob = lr.mix_logit.data.clone()
with torch.no_grad():
    for g_val in [0.00, 0.06, 0.10, 0.14, 0.20, 0.30, 0.50, 1.00]:
        out = {}
        for tag, blk in [("fw", val_fw), ("fm", val_fm)]:
            xi, yt = blk[:, :-1], blk[:, 1:]
            hp = run_stack_v4(model, model.core.emb(xi).to(torch.bfloat16), 0, PRELUDE_N, drv_v4)
            hc = run_stack_v4(model, hp, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4)
            n = {1: float(chunked_nll_nograd(model, _coda_v4(model, hc, drv_v4), yt).mean())}
            for k in range(2, 7):
                s = k - 2
                b = float(torch.sigmoid(ob[s]))
                c = lr.loop_cond_up(F.silu(lr.loop_embed[s]))
                xin = (hp.float() * (1.0 - b) + lr.ln_rec(hc.float()) * b + c.float()).to(torch.bfloat16)
                hn = run_stack_v4(model, xin, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4)
                hc = (hc.float() + g_val * (hn.float() - hc.float())).to(torch.bfloat16)
                if k in (2, 4, 6):
                    n[k] = float(chunked_nll_nograd(model, _coda_v4(model, hc, drv_v4), yt).mean())
            out[tag] = n
        fw, fm = out["fw"], out["fm"]
        print(f"  g={g_val:4.2f}: fw(K2-1={fw[2]-fw[1]:+.5f}, K4-1={fw[4]-fw[1]:+.5f}, K6-1={fw[6]-fw[1]:+.5f}) | fm(K2-1={fm[2]-fm[1]:+.5f}, K4-1={fm[4]-fm[1]:+.5f}, K6-1={fm[6]-fm[1]:+.5f})", flush=True)

print("\n=== B. PER-TOKEN HINGE vs PURE CE vs SEQ-MEAN HINGE dG/dB ON VAL_FW(4) ===")
blk = val_fw[:4]; sc = torch.ones((4, 513), device=model.dev)
xi, yt = blk[:, :-1], blk[:, 1:]
B, T = yt.shape; N = float(B * T)
for km in (4, 6):
    # 1. Pure CE
    model.zero_grad(set_to_none=True)
    l_ce, _ = loopgain_fast_microbatch(model, blk, sc, drv_v4, k_max=km, lambda_mono=0.0, lambda_raw=0.0, bptt_window=0, direct_grad_scale=0.25)
    l_ce.backward()
    dg_ce = [round(x, 6) for x in lr.gamma_logit.grad[:5].float().tolist()]
    db_ce = [round(x, 6) for x in lr.mix_logit.grad[:5].float().tolist()]

    # 2. Per-token hinge (live bug, lambda_raw=0 to isolate mono!)
    model.zero_grad(set_to_none=True)
    l_tok, _ = loopgain_fast_microbatch(model, blk, sc, drv_v4, k_max=km, lambda_mono=0.55, lambda_raw=0.0, mono_margin=0.03, ref_rows=2, bptt_window=0, direct_grad_scale=0.25)
    l_tok.backward()
    dg_tok = [round(x, 6) for x in lr.gamma_logit.grad[:5].float().tolist()]
    db_tok = [round(x, 6) for x in lr.mix_logit.grad[:5].float().tolist()]

    # 3. Sequence-mean hinge (zero token selection bias!): ReLU(seq_mean_k - seq_mean_ref + 0.03)
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        hp0 = run_stack_v4(model, model.core.emb(xi).to(torch.bfloat16), 0, PRELUDE_N, drv_v4)
        hk1 = run_stack_v4(model, hp0, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4)
        nll1_seq = chunked_nll_nograd(model, _coda_v4(model, hk1, drv_v4), yt).view(B, T).mean(dim=1)
    # Forward with full BPTT from hk1.detach()
    hc = hk1.detach()
    for li in range(1, km):
        s = min(li - 1, lr.max_loops - 1)
        b = torch.sigmoid(lr.mix_logit[s]); g = torch.tanh(lr.gamma_logit[s])
        c = lr.loop_cond_up(F.silu(lr.loop_embed[s]))
        xin = (hp0.float() * (1.0 - b) + lr.ln_rec(hc.float()) * b + c.float()).to(torch.bfloat16)
        hn = run_stack_v4(model, xin, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4)
        hc = (hc.float() + g * (hn.float() - hc.float())).to(torch.bfloat16)
    h_coda = _coda_v4(model, hc, drv_v4)
    # Check per-sequence mean NLL without grad to determine uniform sequence weight (exact derivative of ReLU(mean_k - mean_1 + m)!)
    with torch.no_grad():
        nllk_seq = chunked_nll_nograd(model, h_coda, yt).view(B, T).mean(dim=1)
        active_seq = ((nllk_seq - nll1_seq + 0.03) > 0.0).float()  # [B]
    seq_mult = (1.0 + 0.55 * active_seq)[:, None].expand(B, T)  # UNIFORM across all tokens in each sequence!
    l_seq, _ = fused_ar_ce(model, h_coda, yt, seq_mult * (1.0 / N), direct_grad_scale=0.25)
    l_seq.backward()
    dg_seq = [round(x, 6) for x in lr.gamma_logit.grad[:5].float().tolist()]
    db_seq = [round(x, 6) for x in lr.mix_logit.grad[:5].float().tolist()]

    print(f"K{km} pure_CE  : dG={dg_ce} | dB={db_ce}")
    print(f"K{km} tok_hinge: dG={dg_tok} | dB={db_tok}   <-- SIGN FLIP BUG (lambda_raw=0!)")
    print(f"K{km} seq_hinge: dG={dg_seq} | dB={db_seq}   <-- AMPLIFIES NEGATIVE (active_seq={active_seq.tolist()})")

print(f"[VERIFY DONE in {time.monotonic()-t0:.1f}s]")
