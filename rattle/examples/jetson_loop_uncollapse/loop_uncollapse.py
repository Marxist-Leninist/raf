#!/usr/bin/env python3
"""AGILLM-3 700M Recurrent-Depth Un-Collapse Module (100% 324-tensor schema compatible).

Verified GPU root cause of gamma=0.06 & mix_logit=-0.95 collapse (diag_lean.txt / verify_hinge.txt):
  Per-token ReLU(nll_k(i) - nll_ref(i) + margin) creates a selection bias that puts +110% extra
  gradient weight exclusively on tokens where d(nll)/d(gamma) > 0, flipping dL/dgamma[0..4] and
  dL/dmix[0..4] from strongly NEGATIVE (wants to open) to strongly POSITIVE (slams shut to 0.06).

Exact Fix:
  1. Sequence-Mean Monotonic Hinge: ReLU(mean_seq(nll_k) - mean_seq(nll_ref) + margin)
     Implemented with ZERO extra backward cost via a uniform per-sequence scalar multiplier
     (1 + lambda_seq_mono * 1[mean_seq(nll_k) > mean_seq(nll_ref) - margin]) across all tokens
     in each sequence. Zero token selection bias; exact gradient of sequence-level hinge;
     amplifies the true negative dL/dgamma and dL/dmix by 1.55x instead of flipping their sign!
  2. Full BPTT across recurrent loops (with activation checkpointing on K>=4 so peak VRAM stays
     <= 11.5 GiB) so ALL 5 loop slots 0..4 receive clean, un-truncated credit assignment.
  3. Projected-Adam boundary unsticking: clear stale downward-pushing momentum m[i] > 0 on the
     gamma_min floor (and upward-pushing m[i] < 0 on gamma_max ceiling), preserving escape momentum.
  4. Drop lambda_raw (verified NLL_raw > NLL_cur and fights residual refinement).
"""
from __future__ import annotations
import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_mod


@torch.no_grad()
def projected_clamp_loop_gates(model, gamma_min: float = 0.06, gamma_max: float = 0.65, opt=None, drv_uc=None) -> None:
    """Clamp gamma_logit[:5] & FP32 master AND clear outward-pushing Adam momentum on active bounds (SM87 CUBIN fastpath)."""
    p_g = model.loop_retrofit.gamma_logit
    st = opt.state.get(id(p_g)) if opt is not None else None
    master = st.get("master") if st is not None else None
    mom = st.get("m") if st is not None else None
    if drv_uc is not None and p_g.is_cuda:
        if master is not None and master.is_cuda and p_g.dtype == torch.bfloat16:
            drv_uc.projected_clamp_loop_gates_master_bf16(master, p_g.data, mom, gamma_min=gamma_min, gamma_max=gamma_max, n=5)
            return
        if master is None and p_g.dtype == torch.float32 and hasattr(drv_uc, "projected_clamp_loop_gates_f32"):
            drv_uc.projected_clamp_loop_gates_f32(p_g.data, mom, gamma_min=gamma_min, gamma_max=gamma_max, n=5)
            return
    lo, hi = math.atanh(gamma_min), math.atanh(gamma_max)
    src = master if master is not None else p_g.data
    at_lo = src[:5] <= (lo + 1e-6)
    at_hi = src[:5] >= (hi - 1e-6)
    p_g.data[:5].clamp_(min=lo, max=hi)
    if master is not None:
        master.data[:5].clamp_(min=lo, max=hi)
        if p_g.dtype != master.dtype:
            p_g.data[:5].copy_(master.data[:5].to(p_g.dtype))
    if st is not None and "m" in st:
        m = st["m"]
        m.data[:5] = torch.where(at_lo & (m.data[:5] > 0.0), torch.zeros_like(m.data[:5]), m.data[:5])
        m.data[:5] = torch.where(at_hi & (m.data[:5] < 0.0), torch.zeros_like(m.data[:5]), m.data[:5])


@torch.no_grad()
def clear_stale_loop_momentum(model, opt) -> None:
    """Clear stale positive (collapse-era) Adam first moment on gamma_logit and mix_logit at handoff."""
    lr = model.loop_retrofit
    for p in (lr.gamma_logit, lr.mix_logit):
        st = opt.state.get(id(p))
        if st is not None and "m" in st:
            st["m"].data[:5] = torch.clamp(st["m"].data[:5], max=0.0)


def compute_seq_mono_multipliers(
    nll_k_flat: torch.Tensor,
    nll_ref_flat: torch.Tensor,
    B: int,
    T: int,
    lambda_seq_mono: float,
    mono_margin: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute uniform per-sequence weights [B, T] for exact gradient of:
         mean_tok(nll_k) + lambda_seq_mono * mean_seq(ReLU(mean_tok_s(nll_k) - mean_tok_s(nll_ref) + margin))
    Zero per-token selection bias because every token in sequence b receives the exact same multiplier.
    """
    seq_k = nll_k_flat.view(B, T).mean(dim=1)
    seq_ref = nll_ref_flat.view(B, T).mean(dim=1)
    active = ((seq_k - seq_ref + mono_margin) > 0.0).float()  # [B]
    mult = (1.0 + lambda_seq_mono * active)[:, None].expand(B, T)
    return mult, active


def seqmono_loop_microbatch(
    model,
    batch_ids: torch.Tensor,
    token_scale: Optional[torch.Tensor],
    drv_v4,
    *,
    k_max: int,
    lambda_seq_mono: float = 0.55,
    mono_margin: float = 0.03,
    direct_grad_scale: float = 0.25,
    use_bias_relu: bool = True,
    bptt_window: int = 0,
    detach_k1_for_deep: bool = False,
    drv_uc=None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Unbiased sequence-mean monotonic loop-gain microbatch (0 schema change, exact serving forward).

    - When k_max == 1: standard K=1 AR CE.
    - When k_max >= 2:
      * Exact forward: x_in = (1-beta)*h_pre + beta*ln_rec(h_cur) + cond; h_cur = h_cur + gamma*(h_new - h_cur)
      * Full BPTT when bptt_window == 0 (with activation checkpointing on K>=4 to fit <= 11.5 GiB).
      * Sequence-mean monotonic hinge (NOT per-token!) against K=1 (for K<=4) or K=2 (for K>=6).
        Every token in an active sequence receives identical weight -> ZERO token selection bias!
    """
    from smartfast_v42 import PRELUDE_N, CORE_N, run_stack_v4, _coda_v4, chunked_nll_nograd, fused_ar_ce

    xi, yt = batch_ids[:, :-1], batch_ids[:, 1:]
    B, T = yt.shape
    N = float(B * T)

    if token_scale is not None:
        tw = token_scale[:, 1:].to(device=xi.device, dtype=torch.float32)
        tw = tw / tw.mean().clamp_min(1e-6)
    else:
        tw = torch.ones((B, T), device=xi.device, dtype=torch.float32)

    if k_max == 1:
        x0 = model.core.emb(xi).to(torch.bfloat16)
        h_pre = run_stack_v4(model, x0, 0, PRELUDE_N, drv_v4, use_bias_relu=use_bias_relu)
        h_cur = run_stack_v4(model, h_pre, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4, use_bias_relu=use_bias_relu)
        hc1 = _coda_v4(model, h_cur, drv_v4, use_ckpt=False, use_bias_relu=use_bias_relu)
        loss1, nll1 = fused_ar_ce(model, hc1, yt, tw * (1.0 / N), direct_grad_scale=direct_grad_scale)
        return loss1, {"k1": float(nll1.mean().item())}

    lr = model.loop_retrofit
    use_trunc = (bptt_window > 0) and (k_max > bptt_window)
    grad_start_pass = (k_max - bptt_window) if use_trunc else 0

    if use_trunc or detach_k1_for_deep:
        with torch.no_grad():
            x0 = model.core.emb(xi).to(torch.bfloat16)
            h_pre = run_stack_v4(model, x0, 0, PRELUDE_N, drv_v4, use_bias_relu=use_bias_relu)
            h_cur = run_stack_v4(model, h_pre, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4, use_bias_relu=use_bias_relu)
    else:
        x0 = model.core.emb(xi).to(torch.bfloat16)
        h_pre = run_stack_v4(model, x0, 0, PRELUDE_N, drv_v4, use_bias_relu=use_bias_relu)
        if k_max >= 4:
            h_cur = ckpt_mod.checkpoint(
                lambda t: run_stack_v4(model, t, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4, use_bias_relu=use_bias_relu),
                h_pre, use_reentrant=False,
            )
        else:
            h_cur = run_stack_v4(model, h_pre, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4, use_bias_relu=use_bias_relu)

    h_k1_det = h_cur.detach()
    h_k2_det = None

    for li in range(1, k_max):
        slot = min(li - 1, lr.max_loops - 1)
        if li < grad_start_pass:
            with torch.no_grad():
                beta_t = torch.sigmoid(lr.mix_logit[slot])
                gamma_t = torch.tanh(lr.gamma_logit[slot])
                cond = lr.loop_cond_up(F.silu(lr.loop_embed[slot]))
                h_rec = lr.ln_rec(h_cur.float())
                x_in = (h_pre.float() * (1.0 - beta_t) + h_rec * beta_t + cond.float()).to(torch.bfloat16)
                h_new = run_stack_v4(model, x_in, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4, use_bias_relu=use_bias_relu)
                h_cur = (h_cur.float() + gamma_t * (h_new.float() - h_cur.float())).to(torch.bfloat16)
        else:
            beta = torch.sigmoid(lr.mix_logit[slot])
            gamma = torch.tanh(lr.gamma_logit[slot])
            cond = lr.loop_cond_up(F.silu(lr.loop_embed[slot]))
            h_rec = lr.ln_rec(h_cur.float())
            x_in = (h_pre.float() * (1.0 - beta) + h_rec * beta + cond.float()).to(torch.bfloat16)
            need_ckpt = (not use_trunc) and (k_max >= 4) and (li < k_max - 1)
            if need_ckpt:
                h_new = ckpt_mod.checkpoint(
                    lambda t: run_stack_v4(model, t, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4, use_bias_relu=use_bias_relu),
                    x_in, use_reentrant=False,
                )
            else:
                h_new = run_stack_v4(model, x_in, PRELUDE_N, PRELUDE_N + CORE_N, drv_v4, use_bias_relu=use_bias_relu)
            h_cur = (h_cur.float() + gamma * (h_new.float() - h_cur.float())).to(torch.bfloat16)
        if li == 1:
            h_k2_det = h_cur.detach()

    hc_max = _coda_v4(model, h_cur, drv_v4, use_ckpt=False, use_bias_relu=use_bias_relu)
    depth_nlls: Dict[str, float] = {}

    if lambda_seq_mono > 0.0:
        with torch.no_grad():
            h_ref_src = h_k2_det if (k_max >= 6 and h_k2_det is not None) else h_k1_det
            hc_ref = _coda_v4(model, h_ref_src, drv_v4, use_ckpt=False, use_bias_relu=use_bias_relu)
            nll_ref = chunked_nll_nograd(model, hc_ref, yt, chunk_rows=512)
            nll_cur_ng = chunked_nll_nograd(model, hc_max.detach(), yt, chunk_rows=512)
            if drv_uc is not None and tw.is_cuda:
                eff_w = drv_uc.seq_mono_weights_f32(tw, nll_cur_ng, nll_ref, B, T, lambda_seq_mono, mono_margin)
                depth_nlls["ref"] = float(nll_ref.mean().item())
            else:
                seq_mult, active_seq = compute_seq_mono_multipliers(
                    nll_cur_ng, nll_ref, B, T, lambda_seq_mono, mono_margin
                )
                depth_nlls["ref"] = float(nll_ref.mean().item())
                depth_nlls["seq_active_frac"] = float(active_seq.mean().item())
                eff_w = (tw * seq_mult) * (1.0 / N)
    else:
        eff_w = tw * (1.0 / N)

    loss_max, nll_max = fused_ar_ce(
        model, hc_max, yt, eff_w,
        prev_nll=None, mono_w=None,
        direct_grad_scale=direct_grad_scale, drv_lg=None,
    )
    depth_nlls[f"k{k_max}"] = float(nll_max.mean().item())
    return loss_max, depth_nlls


def split_loop_gate_group(model, opt, lr_gates: float) -> None:
    "Move scalar gate logits (gamma_logit, mix_logit) into param_groups[3] while keeping exact order restore."
    merge_loop_gate_group(opt)
    lr = model.loop_retrofit
    gate_ids = {id(lr.gamma_logit), id(lr.mix_logit)}
    orig_order = list(opt.param_groups[2]["params"])
    keep, gates = [], []
    for param in orig_order:
        (gates if id(param) in gate_ids else keep).append(param)
    opt._loop_group2_orig_order = orig_order
    opt.param_groups[2]["params"] = keep
    opt.param_groups.append({"params": gates, "lr": lr_gates, "weight_decay": 0.0, "name": "loop_gates"})


def merge_loop_gate_group(opt) -> None:
    "Restore exact 3-group checkpoint ABI with byte-for-byte identical parameter order in param_groups[2]."
    if len(opt.param_groups) > 3 and opt.param_groups[3].get("name") == "loop_gates":
        orig = getattr(opt, "_loop_group2_orig_order", None)
        if orig is not None:
            opt.param_groups[2]["params"] = list(orig)
        else:
            opt.param_groups[2]["params"].extend(opt.param_groups[3]["params"])
        opt.param_groups.pop(3)
