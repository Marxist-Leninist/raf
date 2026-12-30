#!/usr/bin/env python3
"""Rattle SM87 v4 W8A16 + Maskless Decode-Attn + V-Pad FlashAttn-2 + Ping-Pong Shared-KV CUDA Graph Runner."""
from collections import OrderedDict
import gc
import math
import re
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from rattle_v4_driver import RattleV4Driver, quantize_linear_w8
from rattle_sm87_v3_driver import RattleSM87V3Driver
from modeling_agillm3_looped import (
    AGILLM3LoopedReasoner,
    CODA_N,
    CORE_N,
    PRELUDE_N,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    kv_core_slot,
)

KV_POOL_LEN = 512
MAX_CACHED_GRAPHS = 16

_MATH_EXPR_RE = re.compile(
    r"(\d+\s*[\+\-\*/\^=]\s*[\dxXyYzZ\(])|([a-zA-Z]\s*[\+\-\*/]\s*\d+\s*=)|(\b\d+\s*[xXyYzZ]\b)"
)
_MATH_KW_RE = re.compile(
    r"\b(solve|calculate|compute|evaluate|simplify|factor|differentiate|integrate|"
    r"derivative|integral|equation|algebra|quadratic|polynomial|probability|"
    r"combinatorics|percentage|percent|ratio|fraction|remainder|divisible|lcm|gcd|"
    r"prove|theorem|how many|find x|find y|step by step|step-by-step|think carefully)\b",
    re.IGNORECASE,
)
_CODE_KW_RE = re.compile(
    r"\b(python|javascript|rust|c\+\+|bash|sql|html|css|code|function|script|def |class |algorithm|regex)\b",
    re.IGNORECASE,
)


def classify_auto_mode(prompt: str) -> str:
    """Route math/algebra/logic prompts to <think> and casual/knowledge/coding prompts to clean direct."""
    p = prompt.strip()
    if _CODE_KW_RE.search(p) and not _MATH_EXPR_RE.search(p):
        return "direct"
    if _MATH_EXPR_RE.search(p) or _MATH_KW_RE.search(p):
        return "think"
    return "direct"


def has_repeat_loop(ids: List[int]) -> bool:
    n = len(ids)
    if n < 12:
        return False
    for k in (1, 2, 3, 4, 6, 8, 12, 16):
        reps = 4 if k <= 3 else 3
        if n >= k * reps:
            tail = ids[-k:]
            if all(ids[-(r + 1) * k : -r * k] == tail for r in range(1, reps)):
                return True
    return False


class _CapturedV4Graph:
    """Static-buffer CUDA Graph sharing the runner's single KV pool and scratch buffers."""

    def __init__(self, runner: "RattleV4FastRunner", k_core: int, use_rattle: bool, include_ar: bool):
        self.k_core = k_core
        self.use_rattle = bool(use_rattle and runner.v4_ready)
        self.include_ar = include_ar

        m = runner.model
        dt = runner.dt
        s = runner.s
        pre_k, pre_v = runner.pool_pre_k, runner.pool_pre_v
        core_k, core_v = runner.pool_core_k, runner.pool_core_v
        coda_k, coda_v = runner.pool_coda_k, runner.pool_coda_v
        g_tok, g_pos, g_mask = runner.g_tok, runner.g_pos, runner.g_mask
        g_pos.fill_(0)
        g_tok.fill_(0)
        if not self.use_rattle:
            g_mask.zero_()
            g_mask[:, :, :, 0] = True

        def _body_rattle():
            s["a"].copy_(m.core.emb(g_tok).to(dt))
            cur_in, cur_out = s["a"], s["b"]
            for i in range(PRELUDE_N):
                runner._blk_decode_rattle(i, cur_in, cur_out, pre_k[i], pre_v[i], g_pos)
                cur_in, cur_out = cur_out, cur_in
            s["h_pre"].copy_(cur_in)
            for j in range(CORE_N):
                sl = kv_core_slot(k_core, 0, j)
                runner._blk_decode_rattle(PRELUDE_N + j, cur_in, cur_out, core_k[sl], core_v[sl], g_pos)
                cur_in, cur_out = cur_out, cur_in
            s["h_cur"].copy_(cur_in)
            for li in range(1, k_core):
                ls = min(li - 1, runner.max_loops - 1)
                runner.v4.layernorm_1024(s["h_cur"], runner.ln_rec_w, runner.ln_rec_b, 1e-5, out=s["h_rec"])
                x_mix = runner.v3.fused_loop_mix_bias(
                    s["h_pre"], s["h_rec"], runner.loop_conds_bf16[ls], runner.loop_betas[ls]
                )
                cur_in, cur_out = x_mix, s["b"]
                for j in range(CORE_N):
                    sl = kv_core_slot(k_core, li, j)
                    runner._blk_decode_rattle(PRELUDE_N + j, cur_in, cur_out, core_k[sl], core_v[sl], g_pos)
                    cur_in, cur_out = (cur_out, s["a"]) if j == 0 else (cur_out, cur_in)
                h_upd = runner.v3.gated_residual(s["h_cur"], cur_in, runner.loop_gammas[ls])
                s["h_cur"].copy_(h_upd)
            cur_in, cur_out = s["h_cur"], s["b"]
            for i in range(CODA_N):
                runner._blk_decode_rattle(PRELUDE_N + CORE_N + i, cur_in, cur_out, coda_k[i], coda_v[i], g_pos)
                cur_in, cur_out = (cur_out, s["a"]) if i == 0 else (cur_out, cur_in)
            runner.v4.layernorm_1024(cur_in, runner.final_ln_w, runner.final_ln_b, 1e-5, out=s["h_out"])
            runner.g_h_last.copy_(s["h_out"].float())
            if include_ar:
                runner.v4.w8a16_gemv_f32(s["h_out"], runner.ar_w8, runner.ar_sc, runner.ar_b, out=runner.g_logits)

        def _body_pytorch():
            x = m.core.emb(g_tok).to(dt)
            for i in range(PRELUDE_N):
                x = runner._blk_decode_pytorch(i, x, pre_k[i], pre_v[i], g_pos, g_mask)
            h_pre = x
            h_cur = h_pre
            for j in range(CORE_N):
                sl = kv_core_slot(k_core, 0, j)
                h_cur = runner._blk_decode_pytorch(PRELUDE_N + j, h_cur, core_k[sl], core_v[sl], g_pos, g_mask)
            for li in range(1, k_core):
                ls = min(li - 1, runner.max_loops - 1)
                h_rec = F.layer_norm(h_cur.float(), (runner.d_model,), runner.ln_rec_w.float(), runner.ln_rec_b.float(), 1e-5)
                b = runner.loop_betas[ls]
                x_loop = ((1.0 - b) * h_pre.float() + b * h_rec + runner.loop_conds_f32[ls]).to(dt)
                h_next = x_loop
                for j in range(CORE_N):
                    sl = kv_core_slot(k_core, li, j)
                    h_next = runner._blk_decode_pytorch(PRELUDE_N + j, h_next, core_k[sl], core_v[sl], g_pos, g_mask)
                g = runner.loop_gammas[ls]
                h_cur = (h_cur.float() + g * (h_next.float() - h_cur.float())).to(dt)
            z = h_cur
            for i in range(CODA_N):
                z = runner._blk_decode_pytorch(PRELUDE_N + CORE_N + i, z, coda_k[i], coda_v[i], g_pos, g_mask)
            h_out = F.layer_norm(z, (runner.d_model,), runner.final_ln_w, runner.final_ln_b, 1e-5)
            runner.g_h_last.copy_(h_out.float())
            if include_ar:
                w_ar = runner._dequant(runner.ar_w8, runner.ar_sc)
                runner.g_logits.copy_(F.linear(h_out, w_ar, runner.ar_b)[:, 0, :].float())

        body = _body_rattle if self.use_rattle else _body_pytorch
        v4_saved, v3_saved = runner.v4.total_launches, runner.v3.launch_count
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        v4_cap, v3_cap = runner.v4.total_launches, runner.v3.launch_count
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            body()
        torch.cuda.synchronize()
        self.rattle_launches_per_step = (runner.v4.total_launches - v4_cap) + (runner.v3.launch_count - v3_cap)
        runner.v4.total_launches, runner.v3.launch_count = v4_saved, v3_saved


class RattleV4FastRunner:
    """Zero-copy W8A16 + Rattle SM87 v4 Decode-Attn/LayerNorm/VPad-FA2 + Shared-KV Ping-Pong Runner."""

    def __init__(self, model: AGILLM3LoopedReasoner, v4: RattleV4Driver, v3: RattleSM87V3Driver):
        self.model = model
        self.v4 = v4
        self.v3 = v3
        self.dev = model.dev
        self.dt = model.compute_dtype
        self.n_heads = int(model.cfg["heads"])
        self.d_model = int(model.d_model)
        self.dk = self.d_model // self.n_heads
        self.rank = int(model.cfg["rank"])
        self.scale = 1.0 / math.sqrt(self.dk)
        self.vocab_size = int(model.ar.proj.weight.shape[0])
        self.has_cuda = bool(self.dev.type == "cuda" and torch.cuda.is_available())
        self.v4_ready = bool(
            self.has_cuda and v4.use_cubin and bool(v3 and v3.fns) and self.d_model == 1024 and self.n_heads == 16
        )
        self.has_think_deltas = bool(
            float(model.emb_think_delta.abs().max()) > 0
            or float(model.ar_think_delta.abs().max()) > 0
            or float(model.ar_think_bias.abs().max()) > 0
        )

        # Per-row symmetric INT8 weights (50% DRAM & VRAM, ~0.000-0.003 NLL delta vs BF16)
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
            self.ln1_w.append(b.ln1.weight.detach().to(self.dt).contiguous())
            self.ln1_b.append(b.ln1.bias.detach().to(self.dt).contiguous())
            self.ln2_w.append(b.ln2.weight.detach().to(self.dt).contiguous())
            self.ln2_b.append(b.ln2.bias.detach().to(self.dt).contiguous())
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
            self.loop_conds_f32 = [
                lr.loop_cond_up(F.silu(lr.loop_embed[s])).detach().float().contiguous()
                for s in range(self.max_loops)
            ]
            self.loop_conds_bf16 = [c.to(self.dt).contiguous() for c in self.loop_conds_f32]

        # Free duplicate BF16 linear weights (~700 MiB saved immediately for Jetson training!)
        if self.has_cuda and not self.has_think_deltas:
            for b in model.core.blocks:
                b.mha.q = None; b.mha.k = None; b.mha.v = None; b.mha.proj = None; b.ff = None
            model.ar = None
            gc.collect()
            torch.cuda.empty_cache()

        # Single shared static KV pool (84 layers x 512 tokens = ~264 MiB shared across ALL K=1..6 graphs!)
        self.kv_pool_len = KV_POOL_LEN
        if self.has_cuda:
            nh, dk, rank = self.n_heads, self.dk, self.rank
            self.pool_pre_k = [torch.zeros((1, nh, KV_POOL_LEN, rank), device=self.dev, dtype=self.dt) for _ in range(PRELUDE_N)]
            self.pool_pre_v = [torch.zeros((1, nh, KV_POOL_LEN, dk), device=self.dev, dtype=self.dt) for _ in range(PRELUDE_N)]
            self.pool_core_k = [torch.zeros((1, nh, KV_POOL_LEN, rank), device=self.dev, dtype=self.dt) for _ in range(6 * CORE_N)]
            self.pool_core_v = [torch.zeros((1, nh, KV_POOL_LEN, dk), device=self.dev, dtype=self.dt) for _ in range(6 * CORE_N)]
            self.pool_coda_k = [torch.zeros((1, nh, KV_POOL_LEN, rank), device=self.dev, dtype=self.dt) for _ in range(CODA_N)]
            self.pool_coda_v = [torch.zeros((1, nh, KV_POOL_LEN, dk), device=self.dev, dtype=self.dt) for _ in range(CODA_N)]
            self.g_tok = torch.zeros((1, 1), device=self.dev, dtype=torch.long)
            self.g_pos = torch.zeros((1,), device=self.dev, dtype=torch.long)
            self.g_mask = torch.zeros((1, 1, 1, KV_POOL_LEN), device=self.dev, dtype=torch.bool)
            self.g_h_last = torch.empty((1, 1, self.d_model), device=self.dev, dtype=torch.float32)
            self.g_logits = torch.empty((1, self.vocab_size), device=self.dev, dtype=torch.float32)
            self.s = {
                k: torch.empty((1, 1, d), device=self.dev, dtype=self.dt)
                for k, d in [
                    ("h", 1024), ("qkv", 3072), ("z", 1024), ("x1", 1024), ("h2", 1024),
                    ("ff", 4096), ("a", 1024), ("b", 1024), ("h_pre", 1024), ("h_cur", 1024),
                    ("h_rec", 1024), ("h_out", 1024),
                ]
            }
        self._graphs: "OrderedDict[Tuple[int, bool, bool], _CapturedV4Graph]" = OrderedDict()

    def clear_graphs(self) -> None:
        self._graphs.clear()

    def _dequant(self, w_i8: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        return (w_i8.float() * sc[:, None]).to(self.dt)

    def _ar_logits_step(self, h_last: torch.Tensor, use_rattle: bool) -> torch.Tensor:
        hb = h_last.to(self.dt).contiguous()
        if use_rattle and self.v4_ready:
            return self.v4.w8a16_gemv_f32(hb, self.ar_w8, self.ar_sc, self.ar_b)[0]
        return F.linear(hb, self._dequant(self.ar_w8, self.ar_sc), self.ar_b)[0, 0, :].float()

    def _get_graph(self, k_core: int, use_rattle: bool, include_ar: bool) -> _CapturedV4Graph:
        eff_r = bool(use_rattle and self.v4_ready)
        key = (k_core, eff_r, bool(include_ar))
        g = self._graphs.get(key)
        if g is not None:
            self._graphs.move_to_end(key)
            return g
        while len(self._graphs) >= MAX_CACHED_GRAPHS:
            _, ev = self._graphs.popitem(last=False)
            del ev
        g = _CapturedV4Graph(self, k_core, eff_r, include_ar)
        self._graphs[key] = g
        return g

    def _blk_decode_rattle(self, idx: int, x_in: torch.Tensor, x_out: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor, g_pos: torch.Tensor) -> torch.Tensor:
        v4, s = self.v4, self.s
        v4.layernorm_1024(x_in, self.ln1_w[idx], self.ln1_b[idx], 1e-5, out=s["h"])
        qkv = v4.w8a16_gemv(s["h"], self.qkv_w8[idx], self.qkv_sc[idx], None, out=s["qkv"])
        qk = qkv[:, :, : 2 * self.d_model].view(2, self.n_heads, 1, self.dk)
        qk_p = torch.matmul(qk, self.U_list[idx])
        kb.index_copy_(2, g_pos, qk_p[1:2])
        vb.index_copy_(2, g_pos, qkv[:, :, 2 * self.d_model :].view(1, 1, self.n_heads, self.dk).transpose(1, 2))
        v4.decode_attn(qk_p[0:1].contiguous(), kb, vb, g_pos, out=s["z"])
        v4.w8a16_gemv_add(s["z"], self.proj_w8[idx], self.proj_sc[idx], x_in, None, out=s["x1"])
        v4.layernorm_1024(s["x1"], self.ln2_w[idx], self.ln2_b[idx], 1e-5, out=s["h2"])
        v4.w8a16_gemv_relu(s["h2"], self.ff0_w8[idx], self.ff0_sc[idx], self.ff0_b[idx], out=s["ff"])
        v4.w8a16_gemv_add(s["ff"], self.ff2_w8[idx], self.ff2_sc[idx], s["x1"], self.ff2_b[idx], out=x_out)
        return x_out

    def _blk_decode_pytorch(self, idx: int, x: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor, g_pos: torch.Tensor, g_mask: torch.Tensor) -> torch.Tensor:
        h = F.layer_norm(x, (self.d_model,), self.ln1_w[idx], self.ln1_b[idx], 1e-5)
        qkv = F.linear(h, self._dequant(self.qkv_w8[idx], self.qkv_sc[idx]))
        qk = qkv[:, :, : 2 * self.d_model].view(2, self.n_heads, 1, self.dk)
        qk_p = torch.matmul(qk, self.U_list[idx])
        kb.index_copy_(2, g_pos, qk_p[1:2])
        vb.index_copy_(2, g_pos, qkv[:, :, 2 * self.d_model :].view(1, 1, self.n_heads, self.dk).transpose(1, 2))
        z = F.scaled_dot_product_attention(qk_p[0:1], kb, vb, attn_mask=g_mask, scale=self.scale)
        z = z.transpose(1, 2).reshape(1, 1, self.d_model)
        x1 = x + F.linear(z, self._dequant(self.proj_w8[idx], self.proj_sc[idx]))
        h2 = F.layer_norm(x1, (self.d_model,), self.ln2_w[idx], self.ln2_b[idx], 1e-5)
        ff = F.relu(F.linear(h2, self._dequant(self.ff0_w8[idx], self.ff0_sc[idx]), self.ff0_b[idx]))
        return x1 + F.linear(ff, self._dequant(self.ff2_w8[idx], self.ff2_sc[idx]), self.ff2_b[idx])

    def _blk_prefill(self, idx: int, x: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor, use_rattle: bool) -> torch.Tensor:
        T = x.size(1)
        h = F.layer_norm(x, (self.d_model,), self.ln1_w[idx], self.ln1_b[idx], 1e-5)
        qkv = F.linear(h, self._dequant(self.qkv_w8[idx], self.qkv_sc[idx]))
        qk = qkv[:, :, : 2 * self.d_model].view(1, T, 2, self.n_heads, self.dk).permute(2, 0, 3, 1, 4)
        q = torch.matmul(qk[0], self.U_list[idx])
        k = torch.matmul(qk[1], self.U_list[idx])
        v = qkv[:, :, 2 * self.d_model :].view(1, T, self.n_heads, self.dk).transpose(1, 2)
        kb[:, :, :T, :] = k
        vb[:, :, :T, :] = v
        if use_rattle and self.v4_ready and T >= 8:
            vp = self.v4.vpad64_to_128(v)
            with torch.nn.attention.sdpa_kernel([
                torch.nn.attention.SDPBackend.FLASH_ATTENTION,
                torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
            ]):
                z = self.v4.vunpad128_to_64(F.scaled_dot_product_attention(q, k, vp, is_causal=True, scale=self.scale))
        else:
            z = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        z = z.transpose(1, 2).reshape(1, T, self.d_model)
        x1 = x + F.linear(z, self._dequant(self.proj_w8[idx], self.proj_sc[idx]))
        h2 = F.layer_norm(x1, (self.d_model,), self.ln2_w[idx], self.ln2_b[idx], 1e-5)
        if use_rattle and self.v4_ready:
            ff = self.v4.fused_bias_relu(F.linear(h2, self._dequant(self.ff0_w8[idx], self.ff0_sc[idx])), self.ff0_b[idx])
        else:
            ff = F.relu(F.linear(h2, self._dequant(self.ff0_w8[idx], self.ff0_sc[idx]), self.ff0_b[idx]))
        return x1 + F.linear(ff, self._dequant(self.ff2_w8[idx], self.ff2_sc[idx]), self.ff2_b[idx])

    def _run_prefill(self, ids: torch.Tensor, pre_k, pre_v, core_k, core_v, coda_k, coda_v, k_core: int, use_rattle: bool) -> torch.Tensor:
        x = self.model.core.emb(ids).to(self.dt)
        for i in range(PRELUDE_N):
            x = self._blk_prefill(i, x, pre_k[i], pre_v[i], use_rattle)
        h_pre = x
        h_cur = h_pre
        for j in range(CORE_N):
            sl = kv_core_slot(k_core, 0, j)
            h_cur = self._blk_prefill(PRELUDE_N + j, h_cur, core_k[sl], core_v[sl], use_rattle)
        for li in range(1, k_core):
            ls = min(li - 1, self.max_loops - 1)
            h_rec = F.layer_norm(h_cur.float(), (self.d_model,), self.ln_rec_w.float(), self.ln_rec_b.float(), 1e-5).to(self.dt)
            if use_rattle and self.v4_ready:
                x_loop = self.v3.fused_loop_mix_bias(h_pre, h_rec, self.loop_conds_bf16[ls], self.loop_betas[ls])
            else:
                b = self.loop_betas[ls]
                x_loop = ((1.0 - b) * h_pre.float() + b * h_rec.float() + self.loop_conds_f32[ls]).to(self.dt)
            h_next = x_loop
            for j in range(CORE_N):
                sl = kv_core_slot(k_core, li, j)
                h_next = self._blk_prefill(PRELUDE_N + j, h_next, core_k[sl], core_v[sl], use_rattle)
            if use_rattle and self.v4_ready:
                h_cur = self.v3.gated_residual(h_cur, h_next, self.loop_gammas[ls])
            else:
                g = self.loop_gammas[ls]
                h_cur = (h_cur.float() + g * (h_next.float() - h_cur.float())).to(self.dt)
        z = h_cur
        for i in range(CODA_N):
            z = self._blk_prefill(PRELUDE_N + CORE_N + i, z, coda_k[i], coda_v[i], use_rattle)
        return F.layer_norm(z, (self.d_model,), self.final_ln_w, self.final_ln_b, 1e-5).float()

    def _sample_next(
        self, logits: torch.Tensor, gen_ids: List[int], token_counts: Dict[int, int],
        ngrams: Dict[Tuple[int, ...], set], temperature: float, repetition_penalty: float,
        frequency_penalty: float, no_repeat_ngram_size: int, top_k: int, min_p: float,
        top_p: float, ban_think: bool, think_mode: bool, think_closed: bool, step_i: int, max_new: int,
    ) -> int:
        if ban_think:
            logits[THINK_OPEN_ID] = -1e9
            logits[THINK_CLOSE_ID] = -1e9
        elif think_mode:
            if think_closed:
                logits[THINK_OPEN_ID] = -1e9
                logits[THINK_CLOSE_ID] = -1e9
            else:
                if step_i < 6:
                    logits[THINK_CLOSE_ID] -= 4.0
                close_nudge_at = max(24, int(max_new * 0.65))
                close_force_at = max(32, int(max_new * 0.72))
                if max_new >= 48 and step_i >= close_force_at:
                    return THINK_CLOSE_ID
                if max_new >= 48 and step_i >= close_nudge_at:
                    logits[THINK_CLOSE_ID] += 6.0

        if token_counts and (repetition_penalty > 1.001 or frequency_penalty > 1e-5):
            keys = list(token_counts.keys())
            idx_t = torch.tensor(keys, dtype=torch.long, device=logits.device)
            vals = logits[idx_t]
            if repetition_penalty > 1.001:
                vals = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            if frequency_penalty > 1e-5:
                cnt_t = torch.tensor([token_counts[k] for k in keys], dtype=torch.float32, device=logits.device)
                vals = vals - frequency_penalty * cnt_t
            logits[idx_t] = vals

        if no_repeat_ngram_size >= 2 and len(gen_ids) >= no_repeat_ngram_size - 1:
            banned = ngrams.get(tuple(gen_ids[-(no_repeat_ngram_size - 1) :]))
            if banned:
                logits[torch.tensor(list(banned), dtype=torch.long, device=logits.device)] = -1e9

        if temperature <= 1e-5:
            return int(logits.argmax(-1).item())

        scaled = logits / temperature
        if top_k > 0 and top_k < scaled.size(-1):
            tk_v, tk_i = torch.topk(scaled, top_k)
            probs = F.softmax(tk_v, dim=-1)
            if min_p > 0.0:
                probs = torch.where(probs >= probs.max() * min_p, probs, torch.zeros_like(probs))
            if 0.0 < top_p < 1.0:
                cs = torch.cumsum(probs, dim=-1)
                probs = torch.where((cs - probs) <= top_p, probs, torch.zeros_like(probs))
            probs = probs / probs.sum().clamp_min(1e-9)
            return int(tk_i[torch.multinomial(probs, 1)].item())

        probs = F.softmax(scaled, dim=-1)
        sp, si = torch.sort(probs, descending=True, dim=-1)
        if min_p > 0.0:
            sp = torch.where(sp >= sp[0] * min_p, sp, torch.zeros_like(sp))
        if 0.0 < top_p < 1.0:
            cs = torch.cumsum(sp, dim=-1)
            sp = torch.where((cs - sp) <= top_p, sp, torch.zeros_like(sp))
        sp = sp / sp.sum().clamp_min(1e-9)
        return int(si[torch.multinomial(sp, 1)].item())

    @torch.no_grad()
    def generate(
        self, full_prompt: str, drv_v2, max_new: int = 160, k_core: int = 4, k_ref: int = 0,
        temperature: float = 0.0, repetition_penalty: float = 1.15, frequency_penalty: float = 0.18,
        no_repeat_ngram_size: int = 3, top_k: int = 40, min_p: float = 0.06, top_p: float = 0.90,
        ban_think: bool = False, think_mode: bool = False, use_rattle: bool = True,
    ) -> Tuple[str, int, bool, int]:
        m = self.model
        m.eval(); m.loop_retrofit.eval(); m.refiner.eval()
        ids_list = m.encode_str(full_prompt) or [m.eos_id]
        max_p = len(ids_list)
        max_total = max_p + max_new + 2
        ids = torch.tensor([ids_list], dtype=torch.long, device=self.dev)
        eff_rattle = bool(use_rattle and self.v4_ready)
        use_graph = bool(self.has_cuda and not self.has_think_deltas and max_total <= self.kv_pool_len)
        include_ar = (k_ref == 0)

        v4_0, v3_0, v2_0 = self.v4.total_launches, self.v3.launch_count, drv_v2.total_launches
        if use_graph:
            cg = self._get_graph(k_core, eff_rattle, include_ar=include_ar)
            pre_k, pre_v = self.pool_pre_k, self.pool_pre_v
            core_k, core_v = self.pool_core_k, self.pool_core_v
            coda_k, coda_v = self.pool_coda_k, self.pool_coda_v
            if not eff_rattle:
                self.g_mask.zero_()
                self.g_mask[:, :, :, :max_p] = True
        else:
            nh, dk, rank = self.n_heads, self.dk, self.rank
            pre_k = [torch.zeros((1, nh, max_total, rank), device=self.dev, dtype=self.dt) for _ in range(PRELUDE_N)]
            pre_v = [torch.zeros((1, nh, max_total, dk), device=self.dev, dtype=self.dt) for _ in range(PRELUDE_N)]
            core_k = [torch.zeros((1, nh, max_total, rank), device=self.dev, dtype=self.dt) for _ in range(k_core * CORE_N)]
            core_v = [torch.zeros((1, nh, max_total, dk), device=self.dev, dtype=self.dt) for _ in range(k_core * CORE_N)]
            coda_k = [torch.zeros((1, nh, max_total, rank), device=self.dev, dtype=self.dt) for _ in range(CODA_N)]
            coda_v = [torch.zeros((1, nh, max_total, dk), device=self.dev, dtype=self.dt) for _ in range(CODA_N)]
            cg = None

        h_pre_out = self._run_prefill(ids, pre_k, pre_v, core_k, core_v, coda_k, coda_v, k_core, eff_rattle)
        h_buf = None
        if k_ref > 0:
            h_buf = torch.empty((1, max_total, self.d_model), device=self.dev, dtype=torch.float32)
            h_buf[:, :max_p, :] = h_pre_out
            _, h_ref = m.refiner(h_buf[:, :max_p, :], drv_v2, n_passes=k_ref, attn_mask=None)
            logits = self._ar_logits_step(h_ref[:, -1:, :], eff_rattle).clone()
        else:
            logits = self._ar_logits_step(h_pre_out[:, -1:, :], eff_rattle).clone()

        cur_len = max_p
        gen_ids: List[int] = []
        token_counts: Dict[int, int] = {}
        ngrams: Dict[Tuple[int, ...], set] = {}
        think_closed = False
        graph_launches = 0

        for step_i in range(max_new):
            tid = self._sample_next(
                logits, gen_ids, token_counts, ngrams, temperature, repetition_penalty,
                frequency_penalty, no_repeat_ngram_size, top_k, min_p, top_p,
                ban_think, think_mode, think_closed, step_i, max_new,
            )
            if tid == m.eos_id:
                break
            if tid == THINK_CLOSE_ID:
                think_closed = True
            if no_repeat_ngram_size >= 2 and len(gen_ids) >= no_repeat_ngram_size - 1:
                ngrams.setdefault(tuple(gen_ids[-(no_repeat_ngram_size - 1) :]), set()).add(tid)
            gen_ids.append(tid)
            token_counts[tid] = token_counts.get(tid, 0) + 1

            if has_repeat_loop(gen_ids):
                break
            if len(gen_ids) >= 6 and (len(gen_ids) % 4 == 0):
                txt_so_far = m.decode_ids(gen_ids)
                if "\nUser:" in txt_so_far or "\nQuestion:" in txt_so_far:
                    break
                if "</think>" in txt_so_far and "\n\n" in txt_so_far.split("</think>", 1)[1].lstrip():
                    break
            if step_i + 1 >= max_new:
                break

            if cg is not None:
                self.g_pos.fill_(cur_len)
                if not eff_rattle:
                    self.g_mask[0, 0, 0, cur_len] = True
                self.g_tok.fill_(tid)
                cg.graph.replay()
                graph_launches += cg.rattle_launches_per_step
                cur_len += 1
                if k_ref > 0 and h_buf is not None:
                    h_buf[:, cur_len - 1 : cur_len, :] = self.g_h_last
                    _, h_ref = m.refiner(h_buf[:, :cur_len, :], drv_v2, n_passes=k_ref, attn_mask=None)
                    logits = self._ar_logits_step(h_ref[:, -1:, :], eff_rattle).clone()
                else:
                    logits = self.g_logits[0].clone()
            else:
                g_pos_e = torch.tensor([cur_len], device=self.dev, dtype=torch.long)
                self.s["a"].copy_(m.core.emb(torch.tensor([[tid]], device=self.dev, dtype=torch.long)).to(self.dt))
                cur_in, cur_out = self.s["a"], self.s["b"]
                for i in range(PRELUDE_N):
                    self._blk_decode_rattle(i, cur_in, cur_out, pre_k[i], pre_v[i], g_pos_e)
                    cur_in, cur_out = cur_out, cur_in
                h_pre = cur_in.clone()
                for j in range(CORE_N):
                    sl = kv_core_slot(k_core, 0, j)
                    self._blk_decode_rattle(PRELUDE_N + j, cur_in, cur_out, core_k[sl], core_v[sl], g_pos_e)
                    cur_in, cur_out = cur_out, cur_in
                h_cur = cur_in.clone()
                for li in range(1, k_core):
                    ls = min(li - 1, self.max_loops - 1)
                    self.v4.layernorm_1024(h_cur, self.ln_rec_w, self.ln_rec_b, 1e-5, out=self.s["h_rec"])
                    x_mix = self.v3.fused_loop_mix_bias(h_pre, self.s["h_rec"], self.loop_conds_bf16[ls], self.loop_betas[ls])
                    cur_in, cur_out = x_mix, self.s["b"]
                    for j in range(CORE_N):
                        sl = kv_core_slot(k_core, li, j)
                        self._blk_decode_rattle(PRELUDE_N + j, cur_in, cur_out, core_k[sl], core_v[sl], g_pos_e)
                        cur_in, cur_out = (cur_out, self.s["a"]) if j == 0 else (cur_out, cur_in)
                    h_cur = self.v3.gated_residual(h_cur, cur_in, self.loop_gammas[ls])
                cur_in, cur_out = h_cur, self.s["b"]
                for i in range(CODA_N):
                    self._blk_decode_rattle(PRELUDE_N + CORE_N + i, cur_in, cur_out, coda_k[i], coda_v[i], g_pos_e)
                    cur_in, cur_out = (cur_out, self.s["a"]) if i == 0 else (cur_out, cur_in)
                self.v4.layernorm_1024(cur_in, self.final_ln_w, self.final_ln_b, 1e-5, out=self.s["h_out"])
                cur_len += 1
                if k_ref > 0 and h_buf is not None:
                    h_buf[:, cur_len - 1 : cur_len, :] = self.s["h_out"].float()
                    _, h_ref = m.refiner(h_buf[:, :cur_len, :], drv_v2, n_passes=k_ref, attn_mask=None)
                    logits = self._ar_logits_step(h_ref[:, -1:, :], eff_rattle).clone()
                else:
                    logits = self._ar_logits_step(self.s["h_out"], eff_rattle).clone()

        total_rattle = (self.v4.total_launches - v4_0) + (self.v3.launch_count - v3_0) + (drv_v2.total_launches - v2_0) + graph_launches
        txt = m.decode_ids(gen_ids)
        for cut in ("\nUser:", "\nQuestion:"):
            if cut in txt:
                txt = txt.split(cut, 1)[0]
        return txt.strip(), max(1, len(gen_ids)), use_graph, total_rattle
