#!/usr/bin/env python3
"""1. Held-out FineWeb-Edu & FineMath K1/K4 NLL parity: BF16 vs W8A16 (per-row INT8).
2. Ping-pong zero-copy + native BF16 Rattle v3 loop kernels + Rattle v4 W8A16/Decode-Attn speed K1,K2,K4,K6."""
import gc, json, math, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT_DORY = Path("/mnt/jetson-ssd/dory-distill-700m")
PRETRAIN_ROOT = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain")
PRETRAIN_BEST = PRETRAIN_ROOT / "best_merged_hf"
V3_DIR = PRETRAIN_ROOT / "rattle_ptx_v3"
V4_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(V4_DIR))
sys.path.insert(0, str(V3_DIR))
sys.path.insert(0, str(ROOT_DORY / "rattle_sm87"))
sys.path.insert(0, str(ROOT_DORY))
sys.path.insert(0, str(ROOT_DORY / "base"))

from rattle_v4_driver import RattleV4Driver, quantize_linear_w8
from rattle_sm87_v3_driver import RattleSM87V3Driver
from modeling_agillm3_looped import AGILLM3LoopedReasoner, PRELUDE_N, CORE_N, CODA_N, kv_core_slot


@torch.no_grad()
def eval_nll_subset(model, val_dict, v4, n_rows=8):
    """Exact single-unroll K1/K4 NLL on n_rows from FineWeb & FineMath."""
    dt = model.compute_dtype
    lr = model.loop_retrofit
    betas = [float(torch.sigmoid(lr.mix_logit[s]).item()) for s in range(lr.max_loops)]
    gammas = [float(torch.tanh(lr.gamma_logit[s]).item()) for s in range(lr.max_loops)]
    conds = [lr.loop_cond_up(F.silu(lr.loop_embed[s])).to(dt) for s in range(lr.max_loops)]

    def blk_fwd(blk, x):
        B, T, D = x.shape
        h = blk.ln1(x); m = blk.mha
        q = (m.q(h).view(B, T, m.h, m.dk).transpose(1, 2)) @ m.U
        k = (m.k(h).view(B, T, m.h, m.dk).transpose(1, 2)) @ m.U
        v = m.v(h).view(B, T, m.h, m.dk).transpose(1, 2)
        vp = v4.vpad64_to_128(v)
        with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.FLASH_ATTENTION, torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
            z = v4.vunpad128_to_64(F.scaled_dot_product_attention(q, k, vp, is_causal=True, scale=1.0 / math.sqrt(m.dk)))
        y = x + m.proj(z.transpose(1, 2).reshape(B, T, D))
        return y + blk.ff(blk.ln2(y))

    out = {}
    for name, blocks in val_dict.items():
        sub = blocks[:n_rows].to(model.dev)
        nll = {1: 0.0, 4: 0.0}; cnt = 0
        for b in sub.split(4):
            ids, tgt = b[:, :-1], b[:, 1:]
            x = model.core.emb(ids).to(dt)
            for i in range(PRELUDE_N): x = blk_fwd(model.core.blocks[i], x)
            pre = x; cur = pre
            for i in range(PRELUDE_N, PRELUDE_N + CORE_N): cur = blk_fwd(model.core.blocks[i], cur)
            for k in range(1, 5):
                if k > 1:
                    s = k - 2
                    rec = lr.ln_rec(cur.float()).to(dt)
                    mix = ((1.0 - betas[s]) * pre.float() + betas[s] * rec.float() + conds[s].float()).to(dt)
                    hn = mix
                    for i in range(PRELUDE_N, PRELUDE_N + CORE_N): hn = blk_fwd(model.core.blocks[i], hn)
                    cur = (cur.float() + gammas[s] * (hn.float() - cur.float())).to(dt)
                if k in nll:
                    z = cur
                    for i in range(PRELUDE_N + CORE_N, 24): z = blk_fwd(model.core.blocks[i], z)
                    h = model.core.ln(z)
                    # chunked CE
                    flat_h = h.reshape(-1, h.size(-1)); flat_t = tgt.reshape(-1)
                    loss_sum = 0.0
                    for s0 in range(0, flat_h.size(0), 256):
                        lg = model.ar(flat_h[s0:s0+256]).float()
                        loss_sum += float(F.cross_entropy(lg, flat_t[s0:s0+256], reduction="sum").item())
                    nll[k] += loss_sum
            cnt += tgt.numel()
        out[name] = {f"K{k}": round(v / cnt, 5) for k, v in nll.items()}
    return out


class PingPongW8Decoder:
    """Zero-copy ping-pong + native BF16 Rattle v3 loop kernels + Rattle v4 W8A16/Decode-Attn/LayerNorm."""
    def __init__(self, model: AGILLM3LoopedReasoner, v4: RattleV4Driver, v3: RattleSM87V3Driver):
        self.v4 = v4; self.v3 = v3
        self.dev = model.dev; self.dt = model.compute_dtype
        self.n_heads = int(model.cfg["heads"]); self.d_model = int(model.d_model)
        self.dk = self.d_model // self.n_heads; self.rank = int(model.cfg["rank"])
        self.vocab_size = int(model.ar.proj.weight.shape[0])
        self.emb = model.core.emb
        self.ln_rec = model.loop_retrofit.ln_rec

        self.qkv_w8, self.qkv_sc, self.proj_w8, self.proj_sc = [], [], [], []
        self.ff0_w8, self.ff0_sc, self.ff0_b = [], [], []
        self.ff2_w8, self.ff2_sc, self.ff2_b = [], [], []
        self.ln1_w, self.ln1_b, self.ln2_w, self.ln2_b, self.U_list = [], [], [], [], []
        for b in model.core.blocks:
            wqkv = torch.cat([b.mha.q.weight.detach(), b.mha.k.weight.detach(), b.mha.v.weight.detach()], dim=0)
            wi, sc = quantize_linear_w8(wqkv); self.qkv_w8.append(wi); self.qkv_sc.append(sc)
            wi, sc = quantize_linear_w8(b.mha.proj.weight); self.proj_w8.append(wi); self.proj_sc.append(sc)
            wi, sc = quantize_linear_w8(b.ff[0].weight); self.ff0_w8.append(wi); self.ff0_sc.append(sc)
            self.ff0_b.append(b.ff[0].bias.detach().to(self.dt).contiguous())
            wi, sc = quantize_linear_w8(b.ff[2].weight); self.ff2_w8.append(wi); self.ff2_sc.append(sc)
            self.ff2_b.append(b.ff[2].bias.detach().to(self.dt).contiguous())
            self.ln1_w.append(b.ln1.weight.detach().to(self.dt).contiguous()); self.ln1_b.append(b.ln1.bias.detach().to(self.dt).contiguous())
            self.ln2_w.append(b.ln2.weight.detach().to(self.dt).contiguous()); self.ln2_b.append(b.ln2.bias.detach().to(self.dt).contiguous())
            self.U_list.append(b.mha.U.detach().to(self.dt).contiguous())
        self.ar_w8, self.ar_sc = quantize_linear_w8(model.ar.proj.weight)
        self.ar_b = model.ar.proj.bias.detach().to(self.dt).contiguous()
        self.final_ln_w = model.core.ln.weight.detach().to(self.dt).contiguous()
        self.final_ln_b = model.core.ln.bias.detach().to(self.dt).contiguous()
        self.ln_rec_w = model.loop_retrofit.ln_rec.weight.detach().to(self.dt).contiguous()
        self.ln_rec_b = model.loop_retrofit.ln_rec.bias.detach().to(self.dt).contiguous()

        lr = model.loop_retrofit
        self.max_loops = int(lr.max_loops)
        self.loop_betas = [float(torch.sigmoid(lr.mix_logit[s]).item()) for s in range(self.max_loops)]
        self.loop_gammas = [float(torch.tanh(lr.gamma_logit[s]).item()) for s in range(self.max_loops)]
        with torch.no_grad():
            self.loop_conds_bf16 = [lr.loop_cond_up(F.silu(lr.loop_embed[s])).detach().to(self.dt).contiguous() for s in range(self.max_loops)]

    def _blk(self, idx, x_in, x_out, kb, vb, g_pos, s):
        v4 = self.v4
        v4.layernorm_1024(x_in, self.ln1_w[idx], self.ln1_b[idx], 1e-5, out=s["h"])
        qkv = v4.w8a16_gemv(s["h"], self.qkv_w8[idx], self.qkv_sc[idx], None, out=s["qkv"])
        qk = qkv[:, :, :2 * self.d_model].view(2, self.n_heads, 1, self.dk)
        qk_p = torch.matmul(qk, self.U_list[idx])
        kb.index_copy_(2, g_pos, qk_p[1:2])
        vb.index_copy_(2, g_pos, qkv[:, :, 2 * self.d_model:].view(1, 1, self.n_heads, self.dk).transpose(1, 2))
        v4.decode_attn(qk_p[0:1].contiguous(), kb, vb, g_pos, out=s["z"])
        v4.w8a16_gemv_add(s["z"], self.proj_w8[idx], self.proj_sc[idx], x_in, None, out=s["x1"])
        v4.layernorm_1024(s["x1"], self.ln2_w[idx], self.ln2_b[idx], 1e-5, out=s["h2"])
        v4.w8a16_gemv_relu(s["h2"], self.ff0_w8[idx], self.ff0_sc[idx], self.ff0_b[idx], out=s["ff"])
        v4.w8a16_gemv_add(s["ff"], self.ff2_w8[idx], self.ff2_sc[idx], s["x1"], self.ff2_b[idx], out=x_out)
        return x_out

    def bench_k(self, k_core: int, n_steps: int = 64, pos_init: int = 24):
        dev, dt = self.dev, self.dt
        nh, dk, rank, kv_b = self.n_heads, self.dk, self.rank, 256
        pre_k = [torch.zeros((1, nh, kv_b, rank), device=dev, dtype=dt) for _ in range(PRELUDE_N)]
        pre_v = [torch.zeros((1, nh, kv_b, dk), device=dev, dtype=dt) for _ in range(PRELUDE_N)]
        core_k = [torch.zeros((1, nh, kv_b, rank), device=dev, dtype=dt) for _ in range(k_core * CORE_N)]
        core_v = [torch.zeros((1, nh, kv_b, dk), device=dev, dtype=dt) for _ in range(k_core * CORE_N)]
        coda_k = [torch.zeros((1, nh, kv_b, rank), device=dev, dtype=dt) for _ in range(CODA_N)]
        coda_v = [torch.zeros((1, nh, kv_b, dk), device=dev, dtype=dt) for _ in range(CODA_N)]
        g_tok = torch.tensor([[100]], device=dev, dtype=torch.long)
        g_pos = torch.tensor([pos_init], device=dev, dtype=torch.long)
        g_logits = torch.empty((1, self.vocab_size), device=dev, dtype=torch.float32)
        s = {k: torch.empty((1, 1, d), device=dev, dtype=dt) for k, d in [
            ("h", 1024), ("qkv", 3072), ("z", 1024), ("x1", 1024), ("h2", 1024),
            ("ff", 4096), ("a", 1024), ("b", 1024), ("h_pre", 1024), ("h_cur", 1024), ("h_rec", 1024), ("h_out", 1024)
        ]}

        def body():
            s["a"].copy_(self.emb(g_tok).to(dt))
            cur_in, cur_out = s["a"], s["b"]
            for i in range(PRELUDE_N):
                self._blk(i, cur_in, cur_out, pre_k[i], pre_v[i], g_pos, s)
                cur_in, cur_out = cur_out, cur_in
            # After 8 (even) blocks, result is in s["a"]!
            s["h_pre"].copy_(cur_in)
            for j in range(CORE_N):
                sl = kv_core_slot(k_core, 0, j)
                self._blk(PRELUDE_N + j, cur_in, cur_out, core_k[sl], core_v[sl], g_pos, s)
                cur_in, cur_out = cur_out, cur_in
            s["h_cur"].copy_(cur_in)
            for li in range(1, k_core):
                ls = min(li - 1, self.max_loops - 1)
                self.v4.layernorm_1024(s["h_cur"], self.ln_rec_w, self.ln_rec_b, 1e-5, out=s["h_rec"])
                # Native BF16 Rattle v3 loop mix (ZERO FP32 roundtrips!)
                x_mix = self.v3.fused_loop_mix_bias(s["h_pre"], s["h_rec"], self.loop_conds_bf16[ls], self.loop_betas[ls])
                cur_in, cur_out = x_mix, s["b"]
                for j in range(CORE_N):
                    sl = kv_core_slot(k_core, li, j)
                    self._blk(PRELUDE_N + j, cur_in, cur_out, core_k[sl], core_v[sl], g_pos, s)
                    cur_in, cur_out = (cur_out, s["a"]) if j == 0 else (cur_out, cur_in)
                h_upd = self.v3.gated_residual(s["h_cur"], cur_in, self.loop_gammas[ls])
                s["h_cur"].copy_(h_upd)
            cur_in, cur_out = s["h_cur"], s["b"]
            for i in range(CODA_N):
                self._blk(PRELUDE_N + CORE_N + i, cur_in, cur_out, coda_k[i], coda_v[i], g_pos, s)
                cur_in, cur_out = (cur_out, s["a"]) if i == 0 else (cur_out, cur_in)
            self.v4.layernorm_1024(cur_in, self.final_ln_w, self.final_ln_b, 1e-5, out=s["h_out"])
            self.v4.w8a16_gemv_f32(s["h_out"], self.ar_w8, self.ar_sc, self.ar_b, out=g_logits)

        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st), torch.no_grad():
            for _ in range(3): body()
        torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg), torch.no_grad(): body()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(n_steps):
            g_pos.fill_(pos_init + step)
            cg.replay()
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0
        del cg, pre_k, pre_v, core_k, core_v, coda_k, coda_v
        return round(n_steps / dt_s, 2), round(dt_s, 3)


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    v4 = RattleV4Driver(); v3 = RattleSM87V3Driver()
    val = torch.load(PRETRAIN_ROOT / "val_cache/disjoint_hf_val_seq512.pt", map_location="cpu", weights_only=True)
    m = AGILLM3LoopedReasoner(base_dir=ROOT_DORY / "base", merged_dir=PRETRAIN_BEST, enable_lora=False, compute_dtype=torch.bfloat16, device="cuda")
    m.eval()

    # 1. BF16 held-out NLL
    nll_bf16 = eval_nll_subset(m, val, v4, n_rows=8)

    # 2. Simulate exact W8A16 dequantized weights in-place for held-out NLL check
    orig_w = {}
    for idx, b in enumerate(m.core.blocks):
        for name, lin in [("q", b.mha.q), ("k", b.mha.k), ("v", b.mha.v), ("proj", b.mha.proj), ("ff0", b.ff[0]), ("ff2", b.ff[2])]:
            orig_w[(idx, name)] = lin.weight.data.clone()
            wi, sc = quantize_linear_w8(lin.weight.data)
            lin.weight.data.copy_((wi.float() * sc[:, None]).to(torch.bfloat16))
    orig_ar = m.ar.proj.weight.data.clone()
    wi, sc = quantize_linear_w8(m.ar.proj.weight.data)
    m.ar.proj.weight.data.copy_((wi.float() * sc[:, None]).to(torch.bfloat16))
    nll_w8 = eval_nll_subset(m, val, v4, n_rows=8)

    # Restore exact weights before quantizing fused QKV for PingPongW8Decoder
    for (idx, name), t in orig_w.items():
        b = m.core.blocks[idx]
        ({"q": b.mha.q, "k": b.mha.k, "v": b.mha.v, "proj": b.mha.proj, "ff0": b.ff[0], "ff2": b.ff[2]}[name]).weight.data.copy_(t)
    m.ar.proj.weight.data.copy_(orig_ar)
    del orig_w, orig_ar

    # 3. Build PingPongW8Decoder and FREE BF16 linear weights to prove real VRAM drop!
    dec = PingPongW8Decoder(m, v4, v3)
    for b in m.core.blocks:
        b.mha.q = None; b.mha.k = None; b.mha.v = None; b.mha.proj = None; b.ff = None
    m.ar = None
    gc.collect(); torch.cuda.empty_cache()
    vram_w8_only_mib = round(torch.cuda.memory_allocated() / 1e6, 1)

    speeds = {}
    for k in (1, 2, 4, 6):
        tps, sec = dec.bench_k(k_core=k, n_steps=64)
        speeds[f"K{k}"] = {"tok_s": tps, "sec_64tok": sec}

    diffs = {
        k: {kk: round(nll_w8[k][kk] - nll_bf16[k][kk], 5) for kk in nll_bf16[k]}
        for k in nll_bf16
    }
    rep = {
        "nll_bf16_8rows": nll_bf16,
        "nll_w8a16_8rows": nll_w8,
        "nll_delta_w8_minus_bf16": diffs,
        "vram_w8_only_mib": vram_w8_only_mib,
        "pingpong_w8_speeds_under_training_load": speeds,
    }
    (V4_DIR / "w8a16_nll_and_pingpong_receipt.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))

if __name__ == "__main__":
    main()
