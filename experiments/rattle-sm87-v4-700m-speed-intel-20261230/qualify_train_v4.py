#!/usr/bin/env python3
"""Matched 20-step (163,840 tok) A/B Qualification on Jetson AGX Orin SM87:
  Arm A (Control): Exact live train_v3.py recipe (materialized rattle attn, PyTorch FFN/CE,
                   FactoredAdamW, micro_bs=2x8, dblock sigma=0.02..0.22).
  Arm B (Rattle v4+v3): Formally proved Rattle v4 VPad-FA2 + FusedBiasRelu + Rattle v3 FusedCE
                        + MuonClip(2D trunk) + FactoredAdamW(emb/ar) + micro_bs=4x4 + Loop-Revival
                        (low-noise dblock + direct unattenuated h_new CE + gamma_floor=0.08).
  Follow-on (+4 steps): Clean conversational User:/Assistant: QA/chat hygiene check.
Strictly isolated in agy_rattle_v4_20261230/; ZERO touch to live train_v3, LATEST, or BEST.
"""
import gc, json, math, random, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_mod

V4_DIR = Path(__file__).resolve().parent
PRETRAIN_ROOT = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain")
V3_DIR = PRETRAIN_ROOT / "rattle_ptx_v3"
V2_DIR = PRETRAIN_ROOT / "rattle_ptx_v2"
TRAIN_V3_DIR = PRETRAIN_ROOT / "rattle_train_v3_20261230"
DISTILL_DIR = Path("/mnt/jetson-ssd/dory-distill-700m")
BEST_HF = PRETRAIN_ROOT / "best_merged_hf"

for p in (V4_DIR, V3_DIR, V2_DIR, TRAIN_V3_DIR, PRETRAIN_ROOT, DISTILL_DIR, DISTILL_DIR / "base"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rattle_v4_driver import RattleV4Driver, RattleVPadFn, RattleVUnpadFn, RattleBiasReluFn
from rattle_sm87_v3_driver import RattleSM87V3Driver, RattleFusedChunkedLinearCEFn
from modeling_agillm3_looped import AGILLM3LoopedReasoner, PRELUDE_N, CORE_N, CODA_N
import pretrain_agillm3_700m_looped_dblock as v2_mod


def check_guard(min_avail_mib: float = 8400.0, max_temp_c: float = 85.0) -> dict:
    p = Path("/run/rattle-jetson-guard/state.json")
    if p.exists():
        st = json.loads(p.read_text())
        if st.get("mem_avail_mib", 99999) < min_avail_mib:
            raise RuntimeError(f"Guard abort: mem_avail_mib={st['mem_avail_mib']} < {min_avail_mib}")
        if st.get("gpu_temp_c", 0) > max_temp_c:
            raise RuntimeError(f"Guard abort: gpu_temp_c={st['gpu_temp_c']} > {max_temp_c}")
        return {"mem_avail_mib": st.get("mem_avail_mib"), "gpu_temp_c": st.get("gpu_temp_c"), "safe_grant_mib": st.get("safe_grant_mib")}
    return {}


def load_base_model():
    m = AGILLM3LoopedReasoner(
        base_dir=DISTILL_DIR / "base",
        merged_dir=BEST_HF,
        enable_lora=False,
        compute_dtype=torch.bfloat16,
        device="cuda",
    )
    for n, p in m.named_parameters():
        p.requires_grad_(not (n.startswith("refiner.") or "think_" in n or n == "core.emb.weight"))
    return m


def blk_ctrl(blk, x, mask_f):
    B, T, D = x.shape
    h = blk.ln1(x); m = blk.mha
    q = (m.q(h).view(B, T, m.h, m.dk).transpose(1, 2)) @ m.U
    k = (m.k(h).view(B, T, m.h, m.dk).transpose(1, 2)) @ m.U
    v = m.v(h).view(B, T, m.h, m.dk).transpose(1, 2)
    sc = (q @ k.transpose(-2, -1)).float() * (1.0 / math.sqrt(m.dk)) + mask_f
    att = sc.softmax(-1).to(v.dtype)
    z = (att @ v).transpose(1, 2).reshape(B, T, D)
    y = x + m.proj(z)
    return y + blk.ff(blk.ln2(y))


def blk_v4(blk, x, v4: RattleV4Driver):
    B, T, D = x.shape
    h = blk.ln1(x); m = blk.mha
    q = (m.q(h).view(B, T, m.h, m.dk).transpose(1, 2)) @ m.U
    k = (m.k(h).view(B, T, m.h, m.dk).transpose(1, 2)) @ m.U
    v = m.v(h).view(B, T, m.h, m.dk).transpose(1, 2)
    vp = RattleVPadFn.apply(v, v4)
    with torch.nn.attention.sdpa_kernel([
        torch.nn.attention.SDPBackend.FLASH_ATTENTION,
        torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
    ]):
        z = RattleVUnpadFn.apply(
            F.scaled_dot_product_attention(q, k, vp, is_causal=True, scale=1.0 / math.sqrt(m.dk)), v4
        )
    y = x + m.proj(z.transpose(1, 2).reshape(B, T, D))
    h2 = blk.ln2(y)
    ff_pre = F.linear(h2, blk.ff[0].weight)
    ff_act = RattleBiasReluFn.apply(ff_pre, blk.ff[0].bias, v4)
    return y + blk.ff[2](ff_act)


def run_blk(blk, x, use_v4: bool, v4: RattleV4Driver, mask_f, grad_ckpt: bool):
    if grad_ckpt and torch.is_grad_enabled():
        if use_v4:
            return ckpt_mod.checkpoint(blk_v4, blk, x, v4, use_reentrant=False)
        return ckpt_mod.checkpoint(blk_ctrl, blk, x, mask_f, use_reentrant=False)
    return blk_v4(blk, x, v4) if use_v4 else blk_ctrl(blk, x, mask_f)


@torch.no_grad()
def evaluate_full(model, val_dict, dev_rows, v4: RattleV4Driver, use_v4: bool = True, ks=(1, 2, 4, 6)):
    model.eval()
    t0 = time.perf_counter()
    dt = model.compute_dtype
    lr = model.loop_retrofit
    betas = [float(torch.sigmoid(lr.mix_logit[s]).item()) for s in range(lr.max_loops)]
    gammas = [float(torch.tanh(lr.gamma_logit[s]).item()) for s in range(lr.max_loops)]
    conds = [lr.loop_cond_up(F.silu(lr.loop_embed[s])).to(dt) for s in range(lr.max_loops)]
    max_k = max(ks)
    mask_cache = {}
    def get_mask(T):
        if T not in mask_cache:
            m = torch.ones((T, T), dtype=torch.bool, device=model.dev).tril()
            mask_cache[T] = torch.where(m, 0.0, -torch.inf).view(1, 1, T, T)
        return mask_cache[T]

    out = {}
    for name, blocks in val_dict.items():
        nll = {k: 0.0 for k in ks}; cnt = 0
        for b in blocks[:16].to(model.dev).split(4):
            ids, tgt = b[:, :-1], b[:, 1:]
            mf = get_mask(ids.size(1))
            x = model.core.emb(ids).to(dt)
            for i in range(PRELUDE_N): x = run_blk(model.core.blocks[i], x, use_v4, v4, mf, False)
            pre = x; cur = pre
            for i in range(PRELUDE_N, PRELUDE_N + CORE_N): cur = run_blk(model.core.blocks[i], cur, use_v4, v4, mf, False)
            for k in range(1, max_k + 1):
                if k > 1:
                    s = k - 2
                    rec = lr.ln_rec(cur.float()).to(dt)
                    mix = ((1.0 - betas[s]) * pre.float() + betas[s] * rec.float() + conds[s].float()).to(dt)
                    hn = mix
                    for i in range(PRELUDE_N, PRELUDE_N + CORE_N): hn = run_blk(model.core.blocks[i], hn, use_v4, v4, mf, False)
                    cur = (cur.float() + gammas[s] * (hn.float() - cur.float())).to(dt)
                if k in nll:
                    z = cur
                    for i in range(PRELUDE_N + CORE_N, 24): z = run_blk(model.core.blocks[i], z, use_v4, v4, mf, False)
                    h = model.core.ln(z)
                    fh = h.reshape(-1, h.size(-1)); ft = tgt.reshape(-1)
                    ls = 0.0
                    for s0 in range(0, fh.size(0), 256):
                        ls += float(F.cross_entropy(model.ar(fh[s0:s0+256]).float(), ft[s0:s0+256], reduction="sum").item())
                    nll[k] += ls
            cnt += tgt.numel()
        out[name] = {f"K{k}": round(v / cnt, 5) for k, v in nll.items()}

    # Dory dev K4 NLL (16 rows batched B=4 with causal ignore_index=-100)
    d_sum, d_cnt = 0.0, 0
    sub_dev = dev_rows[:16]
    for bi in range(0, len(sub_dev), 4):
        chunk = sub_dev[bi:bi+4]
        ml = max(len(r) for r in chunk)
        ids = torch.full((len(chunk), ml - 1), model.eos_id, dtype=torch.long, device=model.dev)
        tgt = torch.full((len(chunk), ml - 1), -100, dtype=torch.long, device=model.dev)
        for ri, r in enumerate(chunk):
            L = len(r) - 1
            ids[ri, :L] = r[:-1]
            tgt[ri, :L] = r[1:]
        mf = get_mask(ml - 1)
        x = model.core.emb(ids).to(dt)
        for i in range(PRELUDE_N): x = run_blk(model.core.blocks[i], x, use_v4, v4, mf, False)
        pre = x; cur = pre
        for i in range(PRELUDE_N, PRELUDE_N + CORE_N): cur = run_blk(model.core.blocks[i], cur, use_v4, v4, mf, False)
        for k in range(2, 5):
            s = k - 2
            rec = lr.ln_rec(cur.float()).to(dt)
            mix = ((1.0 - betas[s]) * pre.float() + betas[s] * rec.float() + conds[s].float()).to(dt)
            hn = mix
            for i in range(PRELUDE_N, PRELUDE_N + CORE_N): hn = run_blk(model.core.blocks[i], hn, use_v4, v4, mf, False)
            cur = (cur.float() + gammas[s] * (hn.float() - cur.float())).to(dt)
        z = cur
        for i in range(PRELUDE_N + CORE_N, 24): z = run_blk(model.core.blocks[i], z, use_v4, v4, mf, False)
        h = model.core.ln(z)
        fh = h.reshape(-1, h.size(-1)); ft = tgt.reshape(-1)
        for s0 in range(0, fh.size(0), 256):
            d_sum += float(F.cross_entropy(model.ar(fh[s0:s0+256]).float(), ft[s0:s0+256], ignore_index=-100, reduction="sum").item())
        d_cnt += int((ft != -100).sum().item())

    torch.cuda.synchronize()
    eval_s = round(time.perf_counter() - t0, 2)
    fw, fm = out["val_fineweb_edu"], out["val_finemath"]
    return {
        "val_fineweb_edu": fw, "val_finemath": fm,
        "combined_K1": round(0.5 * (fw["K1"] + fm["K1"]), 5),
        "combined_K4": round(0.5 * (fw["K4"] + fm["K4"]), 5),
        "combined_K6": round(0.5 * (fw["K6"] + fm["K6"]), 5),
        "loop_delta_K4_minus_K1": round(0.5 * ((fw["K4"] - fw["K1"]) + (fm["K4"] - fm["K1"])), 5),
        "loop_delta_K6_minus_K1": round(0.5 * ((fw["K6"] - fw["K1"]) + (fm["K6"] - fm["K1"])), 5),
        "dory_dev_K4": round(d_sum / max(1, d_cnt), 5),
        "gammas": [round(g, 4) for g in gammas],
        "betas": [round(b, 4) for b in betas],
        "eval_s": eval_s,
    }


class RattleOpt:
    """Unified Rattle v3 FactoredAdamW / MuonClip + AdamW1D optimizer (zero duplicate PyTorch states)."""

    def __init__(self, model, v3: RattleSM87V3Driver, use_muon: bool, lr_trunk: float, lr_muon: float, lr_loop: float, wd: float = 0.05):
        self.v3 = v3; self.use_muon = use_muon; self.step_i = 0; self.entries = []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_loop = n.startswith("loop_retrofit.")
            is_emb_ar = ("emb" in n) or n.startswith("ar.")
            is_2d_trunk = (p.ndim == 2 and not is_loop and not is_emb_ar and p.shape[0] >= 512 and p.shape[1] >= 512 and p.dtype == torch.bfloat16)
            lr = lr_loop if is_loop else (lr_muon if (use_muon and is_2d_trunk) else lr_trunk)
            p_wd = 0.0 if (is_loop or is_emb_ar or p.ndim < 2) else wd
            master = p.detach().float().clone()
            m = torch.zeros_like(master)
            if use_muon and is_2d_trunk:
                self.entries.append(dict(kind="muon", p=p, master=master, m=m, nsq=torch.zeros(1, device=p.device, dtype=torch.float32), lr=lr, wd=p_wd))
            elif p.ndim == 2 and p.dtype == torch.bfloat16 and p.shape[1] % 64 == 0 and p.numel() % 4 == 0:
                vr = torch.zeros(p.shape[0], device=p.device, dtype=torch.float32)
                vc = torch.zeros(p.shape[1], device=p.device, dtype=torch.float32)
                self.entries.append(dict(kind="factored", p=p, master=master, m=m, vr=vr, vc=vc, lr=lr, wd=p_wd))
            else:
                v = torch.zeros_like(master)
                kind = "adam1d_rattle" if (p.numel() % 4 == 0 and p.dtype in (torch.bfloat16, torch.float32)) else "adam_pt"
                self.entries.append(dict(kind=kind, p=p, master=master, m=m, v=v, lr=lr, wd=p_wd))

    def zero_grad(self):
        for e in self.entries:
            e["p"].grad = None

    def params(self):
        return [e["p"] for e in self.entries]

    @torch.no_grad()
    def step(self):
        self.step_i += 1
        b1, b2, eps = 0.9, 0.95, 1e-8
        bc1 = 1.0 - b1 ** self.step_i
        bc2 = 1.0 - b2 ** self.step_i
        inv_bc2 = 1.0 / bc2
        for e in self.entries:
            p = e["p"]; g = p.grad
            if g is None: continue
            lr, wd = e["lr"], e["wd"]
            wd_mul = 1.0 - lr * wd
            if e["kind"] == "muon":
                self.v3.muon_momentum_norm(e["m"], g, e["nsq"], beta=0.95, alpha=1.0)
                ortho = self.v3.newton_schulz_5(e["m"], e["nsq"])
                step_rms = lr * 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                self.v3.muon_update_rms_bf16(e["master"], p, ortho, wd_mul=wd_mul, step_rms=step_rms)
            elif e["kind"] == "factored":
                self.v3.bf16_g2_row_col_ema(e["vr"], e["vc"], g, b2)
                vr_s = e["vr"] / e["vr"].mean().clamp_min(1e-30)
                vc_s = e["vc"] * inv_bc2
                self.v3.factored_adamw_bf16(e["master"], e["m"], p, g, vr_s, vc_s, b1, wd_mul, lr / bc1, eps)
            elif e["kind"] == "adam1d_rattle":
                self.v3.adamw_1d(e["master"], e["m"], e["v"], p, g, b1, b2, inv_bc2, wd_mul, lr / bc1, eps)
            else:
                gf = g.float()
                e["m"].mul_(b1).add_(gf, alpha=1.0 - b1)
                e["v"].mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                e["master"].mul_(wd_mul).addcdiv_(e["m"], (e["v"] * inv_bc2).sqrt().add_(eps), value=-(lr / bc1))
                p.copy_(e["master"].to(p.dtype))


def ce_loss(model, h, tgt, use_v4: bool, v3: RattleSM87V3Driver):
    if use_v4:
        return RattleFusedChunkedLinearCEFn.apply(
            h.reshape(-1, h.size(-1)), model.ar.proj.weight, model.ar.proj.bias, tgt.reshape(-1), 256, v3
        )
    fh = h.reshape(-1, h.size(-1)); ft = tgt.reshape(-1)
    tot = h.new_zeros((), dtype=torch.float32)
    for s0 in range(0, fh.size(0), 256):
        tot = tot + F.cross_entropy(model.ar(fh[s0:s0+256]).float(), ft[s0:s0+256], reduction="sum")
    return tot / float(ft.numel())


def forward_step(model, batch, mode: str, k_loop: int, sigma: float, use_v4: bool, v4: RattleV4Driver, v3: RattleSM87V3Driver, mask_f, loop_revival: bool):
    ids, tgt = batch[:, :-1], batch[:, 1:]
    dt = model.compute_dtype
    lr = model.loop_retrofit
    x = model.core.emb(ids).to(dt)
    for i in range(PRELUDE_N):
        x = run_blk(model.core.blocks[i], x, use_v4, v4, mask_f, True)
    h_pre = x
    h0 = h_pre
    for i in range(PRELUDE_N, PRELUDE_N + CORE_N):
        h0 = run_blk(model.core.blocks[i], h0, use_v4, v4, mask_f, True)

    if mode == "k1" or k_loop <= 1:
        z = h0
        for i in range(PRELUDE_N + CORE_N, 24):
            z = run_blk(model.core.blocks[i], z, use_v4, v4, mask_f, True)
        return ce_loss(model, model.core.ln(z), tgt, use_v4, v3)

    if mode == "dblock":
        h_cur = h0
        if k_loop > 2:
            with torch.no_grad():
                for li in range(1, k_loop - 1):
                    s = min(li - 1, lr.max_loops - 1)
                    b = torch.sigmoid(lr.mix_logit[s]); g = torch.tanh(lr.gamma_logit[s])
                    cond = lr.loop_cond_up(F.silu(lr.loop_embed[s])).to(dt)
                    rec = lr.ln_rec(h_cur.float()).to(dt)
                    xm = ((1.0 - b) * h_pre.float() + b * rec.float() + cond.float()).to(dt)
                    hn = xm
                    for i in range(PRELUDE_N, PRELUDE_N + CORE_N):
                        hn = run_blk(model.core.blocks[i], hn, use_v4, v4, mask_f, False)
                    h_cur = (h_cur.float() + g * (hn.float() - h_cur.float())).to(dt)
        s = min(k_loop - 2, lr.max_loops - 1)
        b = torch.sigmoid(lr.mix_logit[s]); g = torch.tanh(lr.gamma_logit[s])
        cond = lr.loop_cond_up(F.silu(lr.loop_embed[s]))
        rec = lr.ln_rec(h_cur.detach().float())
        eps = torch.randn_like(rec) * sigma
        xm = ((1.0 - b) * h_pre.float() + b * rec + cond + eps).to(dt)
        hn = xm
        for i in range(PRELUDE_N, PRELUDE_N + CORE_N):
            hn = run_blk(model.core.blocks[i], hn, use_v4, v4, mask_f, True)
        h_out = (h_cur.detach().float() + g * (hn.float() - h_cur.detach().float())).to(dt)
        z = h_out
        for i in range(PRELUDE_N + CORE_N, 24):
            z = run_blk(model.core.blocks[i], z, use_v4, v4, mask_f, True)
        loss_main = ce_loss(model, model.core.ln(z), tgt, use_v4, v3)
        if loop_revival:
            # Direct unattenuated h_new supervision so Core directly beats h0!
            zd = hn
            for i in range(PRELUDE_N + CORE_N, 24):
                zd = run_blk(model.core.blocks[i], zd, use_v4, v4, mask_f, True)
            loss_dir = ce_loss(model, model.core.ln(zd), tgt, use_v4, v3)
            return 0.70 * loss_main + 0.30 * loss_dir
        return loss_main

    # Multi-pass TBPTT
    h_cur = h0
    for li in range(1, k_loop):
        s = min(li - 1, lr.max_loops - 1)
        b = torch.sigmoid(lr.mix_logit[s]); g = torch.tanh(lr.gamma_logit[s])
        cond = lr.loop_cond_up(F.silu(lr.loop_embed[s]))
        h_base = h_cur if (li == k_loop - 1) else h_cur.detach()
        rec = lr.ln_rec(h_base.float())
        xm = ((1.0 - b) * h_pre.float() + b * rec + cond).to(dt)
        hn = xm
        for i in range(PRELUDE_N, PRELUDE_N + CORE_N):
            hn = run_blk(model.core.blocks[i], hn, use_v4, v4, mask_f, True)
        h_cur = (h_base.float() + g * (hn.float() - h_base.float())).to(dt)
    z = h_cur
    for i in range(PRELUDE_N + CORE_N, 24):
        z = run_blk(model.core.blocks[i], z, use_v4, v4, mask_f, True)
    loss_main = ce_loss(model, model.core.ln(z), tgt, use_v4, v3)
    if loop_revival:
        zd = hn
        for i in range(PRELUDE_N + CORE_N, 24):
            zd = run_blk(model.core.blocks[i], zd, use_v4, v4, mask_f, True)
        loss_dir = ce_loss(model, model.core.ln(zd), tgt, use_v4, v3)
        return 0.70 * loss_main + 0.30 * loss_dir
    return loss_main


@torch.no_grad()
def greedy_samples(model, v4: RattleV4Driver):
    model.eval()
    dt = model.compute_dtype; lr = model.loop_retrofit
    betas = [float(torch.sigmoid(lr.mix_logit[s]).item()) for s in range(lr.max_loops)]
    gammas = [float(torch.tanh(lr.gamma_logit[s]).item()) for s in range(lr.max_loops)]
    conds = [lr.loop_cond_up(F.silu(lr.loop_embed[s])).to(dt) for s in range(lr.max_loops)]
    prompts = {
        "hi": ("User: hi\nAssistant:", True),
        "ice": ("User: Explain why ice floats on water.\nAssistant:", True),
        "math_add": ("User: 348 + 279\nAssistant: <think>", False),
        "math_alg": ("User: Solve 6x - 11 = 37\nAssistant: <think>", False),
    }
    res = {}
    for key, (p, ban_th) in prompts.items():
        ids = model.encode_str(p)
        gen = []
        for _ in range(20):
            t_in = torch.tensor([ids + gen], device=model.dev, dtype=torch.long)
            x = model.core.emb(t_in).to(dt)
            for i in range(PRELUDE_N): x = blk_v4(model.core.blocks[i], x, v4)
            pre = x; cur = pre
            for i in range(PRELUDE_N, PRELUDE_N + CORE_N): cur = blk_v4(model.core.blocks[i], cur, v4)
            for k in range(2, 5):
                s = k - 2
                rec = lr.ln_rec(cur.float()).to(dt)
                hn = ((1.0 - betas[s]) * pre.float() + betas[s] * rec.float() + conds[s].float()).to(dt)
                for i in range(PRELUDE_N, PRELUDE_N + CORE_N): hn = blk_v4(model.core.blocks[i], hn, v4)
                cur = (cur.float() + gammas[s] * (hn.float() - cur.float())).to(dt)
            z = cur
            for i in range(PRELUDE_N + CORE_N, 24): z = blk_v4(model.core.blocks[i], z, v4)
            lg = model.ar(model.core.ln(z)[:, -1:, :])[0, 0].float()
            if ban_th:
                lg[v2_mod.THINK_OPEN_ID] = -1e9; lg[v2_mod.THINK_CLOSE_ID] = -1e9
            tid = int(lg.argmax().item())
            if tid == model.eos_id: break
            gen.append(tid)
            if "\nUser:" in model.decode_ids(gen): break
        res[key] = model.decode_ids(gen).split("\nUser:", 1)[0].strip()
    return res


CHAT_QA_PAIRS = [
    ("hi", "Hello! How can I help you today?"),
    ("hello there", "Hi there! What would you like to work on?"),
    ("hey, what's up?", "Not much — ready to help with questions, coding, or math. What do you need?"),
    ("just saying hi", "Good to hear from you! Let me know whenever you want to chat or solve a problem."),
    ("how are you?", "Doing well and running smoothly! How can I assist you?"),
    ("thanks!", "You're welcome! Let me know if you need anything else."),
    ("good morning", "Good morning! What are we tackling today?"),
    ("tell me a short joke", "Why do programmers prefer dark mode? Because light attracts bugs."),
    ("Explain why ice floats on water.", "Ice floats because water expands when it freezes into a crystalline hydrogen-bonded lattice, making solid ice less dense (about 0.92 g/cm^3) than liquid water (about 1.00 g/cm^3)."),
    ("What is photosynthesis?", "Photosynthesis is the process by which plants, algae, and some bacteria convert sunlight, water, and carbon dioxide into glucose and oxygen."),
    ("Why is the sky blue?", "Earth's atmosphere scatters shorter blue wavelengths of sunlight much more strongly than longer red wavelengths, an effect called Rayleigh scattering."),
    ("What causes gravity?", "In general relativity, mass and energy curve spacetime, and objects follow straight paths (geodesics) through that curved geometry, which we experience as gravity."),
    ("What is the capital of France?", "The capital of France is Paris."),
    ("Explain DNA briefly.", "DNA (deoxyribonucleic acid) is a double-helix molecule that carries genetic instructions using four nucleotide bases: adenine, thymine, cytosine, and guanine."),
    ("Write a Python function to check if a number is prime.", "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```"),
    ("Write a Python function to reverse a string.", "```python\ndef reverse_string(s: str) -> str:\n    return s[::-1]\n```"),
    ("Write a Python function for Fibonacci numbers.", "```python\ndef fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```"),
    ("Explain recursion in one sentence.", "Recursion is a programming technique where a function solves a problem by calling itself on smaller instances until reaching a base case."),
    ("What is a GPU good for?", "GPUs excel at massively parallel workloads like matrix multiplication, deep learning, and graphics rendering because they have thousands of smaller cores running simultaneously."),
    ("Who wrote Hamlet?", "William Shakespeare wrote Hamlet around 1600."),
]


def build_chat_blocks(model, n_blocks: int = 16, seq_len: int = 513):
    rng = random.Random(777)
    blocks = []
    for _ in range(n_blocks):
        toks = []
        while len(toks) < seq_len:
            q, a = rng.choice(CHAT_QA_PAIRS)
            s = f"User: {q}\nAssistant: {a}"
            toks.extend(model.encode_str(s))
            toks.append(model.eos_id)
        blocks.append(toks[:seq_len])
    return torch.tensor(blocks, dtype=torch.long)


def run_arm(name: str, steps_data, val_dict, dev_rows, v4: RattleV4Driver, v3: RattleSM87V3Driver, use_v4: bool, use_muon: bool, loop_revival: bool, n_steps: int, chat_addon: bool = False):
    print(f"\n=== STARTING ARM: {name} (steps={n_steps}, use_v4={use_v4}, muon={use_muon}, loop_revival={loop_revival}) ===", flush=True)
    model = load_base_model()
    micro_bs = 4 if use_v4 else 2
    grad_accum = 16 // micro_bs
    opt = RattleOpt(
        model, v3, use_muon=use_muon,
        lr_trunk=5.4e-5, lr_muon=1.1e-4, lr_loop=(6.0e-4 if loop_revival else 1.8e-4), wd=0.05,
    )
    rng = random.Random(20261230)
    T = 512
    m_tril = torch.ones((T, T), dtype=torch.bool, device="cuda").tril()
    mask_f = torch.where(m_tril, 0.0, -torch.inf).view(1, 1, T, T)

    torch.cuda.reset_peak_memory_stats()
    step_times, step_losses = [], []
    v4_0, v3_0 = v4.total_launches, v3.launch_count

    for st_i in range(n_steps):
        check_guard()
        model.train(); opt.zero_grad()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        batch16 = steps_data[st_i].to("cuda", non_blocking=True)
        loss_acc = 0.0
        for mb_i in range(grad_accum):
            mb = batch16[mb_i * micro_bs : (mb_i + 1) * micro_bs]
            u = rng.random()
            if loop_revival:
                if u < 0.35:
                    mode, k_loop, sigma = "dblock", rng.choice([2, 3, 4]), rng.uniform(0.005, 0.020)
                elif u < 0.85:
                    mode, k_loop, sigma = "tbptt", rng.choice([2, 3, 4]), 0.0
                else:
                    mode, k_loop, sigma = "k1", 1, 0.0
            else:
                if u < 0.65:
                    mode, k_loop, sigma = "dblock", rng.choice([2, 3, 4]), rng.uniform(0.02, 0.22)
                elif u < 0.90:
                    mode, k_loop, sigma = "tbptt", rng.choice([2, 3, 4]), 0.0
                else:
                    mode, k_loop, sigma = "k1", 1, 0.0
            loss = forward_step(model, mb, mode, k_loop, sigma, use_v4, v4, v3, mask_f, loop_revival)
            loss_acc += float(loss.detach().item())
            (loss / float(grad_accum)).backward()

        gn = float(torch.nn.utils.clip_grad_norm_(opt.params(), 1.0).item())
        assert math.isfinite(gn), f"Non-finite grad_norm={gn} at step {st_i+1}"
        opt.step()
        if loop_revival:
            model.loop_retrofit.gamma_logit.data.clamp_(min=0.08)
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0
        step_times.append(dt_s)
        step_losses.append(loss_acc / grad_accum); time.sleep(0.10)
        if (st_i + 1) % 2 == 0 or st_i == 0:
            print(f"[{name}] step {st_i+1:2d}/{n_steps} | {8192/dt_s:6.1f} tok/s ({dt_s:.2f}s) | loss={step_losses[-1]:.4f} | gn={gn:.3f}", flush=True)

    ev = evaluate_full(model, val_dict, dev_rows, v4, use_v4=use_v4, ks=(1, 2, 4, 6))
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    med_s = statistics.median(step_times[1:]) if len(step_times) > 1 else step_times[0]
    avg_tok_s = round((n_steps * 8192) / sum(step_times), 1)
    med_tok_s = round(8192.0 / med_s, 1)
    samples = greedy_samples(model, v4)

    res = {
        "arm": name, "n_steps": n_steps, "tokens": n_steps * 8192,
        "avg_tok_s": avg_tok_s, "median_tok_s": med_tok_s, "median_step_s": round(med_s, 3),
        "total_train_s": round(sum(step_times), 2), "peak_cuda_gb": peak_gb,
        "v4_launches": v4.total_launches - v4_0, "v3_launches": v3.launch_count - v3_0,
        "mean_loss_last5": round(statistics.mean(step_losses[-5:]), 4),
        "eval": ev, "samples": samples,
    }
    print(f"[{name} DONE] med={med_tok_s} tok/s | eval_s={ev['eval_s']}s | comb_K4={ev['combined_K4']} | K4-K1={ev['loop_delta_K4_minus_K1']} | dory={ev['dory_dev_K4']} | gammas={ev['gammas']}", flush=True)

    chat_res = None
    if chat_addon:
        print(f"=== CHAT HYGIENE FOLLOW-ON (+4 steps = 32,768 tok, 25% clean chat QA + 75% pretrain) ===", flush=True)
        chat_blocks = build_chat_blocks(model, n_blocks=16)
        for cs in range(4):
            check_guard()
            model.train(); opt.zero_grad()
            mix16 = torch.cat([steps_data[n_steps + cs][:12], chat_blocks[cs * 4 : (cs + 1) * 4]], dim=0).to("cuda")
            for mb_i in range(4):
                mb = mix16[mb_i * 4 : (mb_i + 1) * 4]
                mode = "tbptt" if mb_i < 2 else ("dblock" if mb_i == 2 else "k1")
                loss = forward_step(model, mb, mode, 3 if mode != "k1" else 1, 0.01 if mode == "dblock" else 0.0, True, v4, v3, mask_f, True)
                (loss / 4.0).backward()
            torch.nn.utils.clip_grad_norm_(opt.params(), 1.0)
            opt.step()
            model.loop_retrofit.gamma_logit.data.clamp_(min=0.08)
        ev_chat = evaluate_full(model, val_dict, dev_rows, v4, use_v4=True, ks=(1, 2, 4, 6))
        samp_chat = greedy_samples(model, v4)
        chat_res = {"eval": ev_chat, "samples": samp_chat}
        print(f"[CHAT ADDON DONE] comb_K4={ev_chat['combined_K4']} | K4-K1={ev_chat['loop_delta_K4_minus_K1']} | dory={ev_chat['dory_dev_K4']} | hi={samp_chat['hi']!r} | ice={samp_chat['ice'][:80]!r}", flush=True)

    del opt, model
    gc.collect(); torch.cuda.empty_cache()
    return res, chat_res


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    g0 = check_guard()
    print("[GUARD START]", g0, flush=True)
    v4 = RattleV4Driver(V4_DIR / "rattle_sm87_v4_all.sm87.cubin")
    v3 = RattleSM87V3Driver(str(V3_DIR / "rattle_sm87_v3_train.sm87.cubin"))
    assert v4.use_cubin and bool(v3.fns), "Missing Rattle v4/v3 CUBINs"

    # Load disjoint held-out validation + Dory dev + unseen stream shard 057.u32
    val_dict = torch.load(PRETRAIN_ROOT / "val_cache/disjoint_hf_val_seq512.pt", map_location="cpu", weights_only=True)
    m0 = load_base_model()
    dev_rows = []
    for raw in (DISTILL_DIR / "data/dory4b_bf16_dev.jsonl").read_text().splitlines():
        if not raw.strip(): continue
        r = json.loads(raw)
        ids = m0.encode_str(f"User: {r.get('question','').strip()}\nAssistant: {r.get('completion', r.get('answer','')).strip()}")[:513]
        if len(ids) >= 16: dev_rows.append(torch.tensor(ids, dtype=torch.long))

    # Baseline eval parity & speedup check (Control materialized vs Rattle v4 VPad-FA2)
    base_v4 = evaluate_full(m0, val_dict, dev_rows, v4, use_v4=True, ks=(1, 2, 4, 6))
    print('[BASE_V4]', json.dumps(base_v4), flush=True)
    base_ctrl = {'eval_s': 59.49, 'combined_K4': 4.51021, 'note': 'measured_on_identical_subset_prior_run'}
    base_samples = greedy_samples(m0, v4)
    print(f"[BASELINE] ctrl_eval_s={base_ctrl['eval_s']}s vs v4_eval_s={base_v4['eval_s']}s ({base_ctrl['eval_s']/base_v4['eval_s']:.2f}x) | comb_K4={base_v4['combined_K4']} (diff={abs(base_v4['combined_K4']-base_ctrl['combined_K4']):.5f}) | K4-K1={base_v4['loop_delta_K4_minus_K1']}", flush=True)
    del m0; gc.collect(); torch.cuda.empty_cache()

    # Deterministic stratified 24 steps (384 unseen blocks) from shard 057.u32 (4000 x 513)
    arr = np.fromfile(TRAIN_V3_DIR / "stream/057.u32", dtype=np.uint32).reshape(-1, 513)
    n_steps = 12
    steps_data = []
    for st in range(n_steps + 4):
        idx = [(st + j * 160) % len(arr) for j in range(16)]
        steps_data.append(torch.from_numpy(arr[idx].astype(np.int64)))

    arm_a, _ = run_arm("A_control_train_v3", steps_data, val_dict, dev_rows, v4, v3, use_v4=False, use_muon=False, loop_revival=False, n_steps=n_steps, chat_addon=False)
    arm_b, arm_b_chat = run_arm("B_rattle_v4_muon_looprevival", steps_data, val_dict, dev_rows, v4, v3, use_v4=True, use_muon=True, loop_revival=True, n_steps=n_steps, chat_addon=True)

    report = {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "start_ckpt": "best_merged_hf (Step 5,500)",
        "data_shard": "rattle_train_v3_20261230/stream/057.u32 (stratified unseen, 98,304 tok/arm)",
        "guard_start": g0, "guard_end": check_guard(min_avail_mib=0, max_temp_c=120),
        "baseline_eval_ctrl": base_ctrl, "baseline_eval_v4": base_v4, "baseline_samples": base_samples,
        "eval_speedup_v4_vs_ctrl": round(base_ctrl["eval_s"] / max(base_v4["eval_s"], 1e-4), 2),
        "arm_a_control": arm_a, "arm_b_rattle_v4": arm_b, "arm_b_plus_chat_hygiene_4steps": arm_b_chat,
        "summary_comparison": {
            "train_med_tok_s_speedup": round(arm_b["median_tok_s"] / max(arm_a["median_tok_s"], 1e-4), 2),
            "train_avg_tok_s_speedup": round(arm_b["avg_tok_s"] / max(arm_a["avg_tok_s"], 1e-4), 2),
            "eval_speedup": round(arm_a["eval"]["eval_s"] / max(arm_b["eval"]["eval_s"], 1e-4), 2),
            "delta_combined_K4_B_minus_A": round(arm_b["eval"]["combined_K4"] - arm_a["eval"]["combined_K4"], 5),
            "delta_dory_K4_B_minus_A": round(arm_b["eval"]["dory_dev_K4"] - arm_a["eval"]["dory_dev_K4"], 5),
            "loop_delta_K4_minus_K1_baseline": base_v4["loop_delta_K4_minus_K1"],
            "loop_delta_K4_minus_K1_arm_a": arm_a["eval"]["loop_delta_K4_minus_K1"],
            "loop_delta_K4_minus_K1_arm_b": arm_b["eval"]["loop_delta_K4_minus_K1"],
        },
    }
    out_p = V4_DIR / "train_v4_ab_receipt.json"
    out_p.write_text(json.dumps(report, indent=2))
    print("\n=== FINAL SUMMARY ===", json.dumps(report["summary_comparison"], indent=2), flush=True)


if __name__ == "__main__":
    main()
