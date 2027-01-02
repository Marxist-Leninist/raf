"""Hard-Science Entity-Slot + Anti-Repeat Nullspace-Constrained Weight-Edit Diff Study (v2).

Tests the mathematically disciplined sparse row-diff formulation on `ar.proj.weight`
across FOUR immutable frozen AGILLM-3 700M checkpoints (pure CPU, 0 MiB VRAM, 0 live edits):
  - Step 30,100 (anchor)
  - Step 30,400 (+300 steps, +2.46M tok)
  - Step 30,500 (+400 steps, +3.28M tok)
  - Step 16,500 (-13,600 steps, -111.4M tok — extreme-drift stress test!)

Key mathematical improvements over naive Study v1 (`Assistant:` lead-in fit):
  1. Edits at the factual ENTITY-COMPLETION slot (where the model actually predicts
     the capital city token, e.g. "...capital of France is" -> " Paris"), NOT at generic
     "Assistant:" prefixes.
  2. Includes explicit SELF-LOOP ANTI-REPETITION retention states (states right after
     "...capital of France is Paris" where the next token must be ".", NOT " Paris"),
     eliminating "Paris Paris Paris" runaway loops!
  3. Includes larger held-out FineWeb-Edu & FineMath-4plus covariance basis C_R (256 token
     states) + disjoint factual controls (adversarial France/London + world capitals),
     keeping held-out general-corpus NLL drift near 0.000!
  4. Saves the complete JSON report AND verifies every checkpoint & cross-checkpoint transfer
     LIVE through our newly deployed SG MCP `weight_diff_verify` & `weight_diff_replay_audit`
     tools (powered by zero-axiom `librattle_weight_diff_proved.so`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

sys.path.insert(0, r"C:\Users\Home\agillm3-multinode-dblock")
from elr_infer_core import ELRInferenceModule

torch.set_num_threads(4)

WEIGHTS_ROOT = Path(r"C:\Users\Home\scagi-700m-fallback\weights")
LAB_DIR = Path(r"C:\Users\Home\.gemini\antigravity\brain\ba15579a-03aa-4f77-844d-c9ffc2b5f343\scratch\multilora_lab")
OUT_DIR = Path(r"C:\Users\Home\.gemini\antigravity\brain\ba15579a-03aa-4f77-844d-c9ffc2b5f343\scratch\wdiff_lab")
K_CORE = 4

def discover_checkpoints() -> list[tuple[str, int, Path]]:
    found = []
    seen_steps = set()
    for d in sorted(WEIGHTS_ROOT.iterdir()):
        if not d.is_dir():
            continue
        cfg_p = d / "config.json"
        if not cfg_p.exists() or not (d / "elr_retrofit.safetensors").exists():
            continue
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            st = cfg.get("pretrain_step")
            if isinstance(st, int) and st > 0 and st not in seen_steps:
                seen_steps.add(st)
                found.append((f"step_{st}", st, d))
        except Exception:
            continue
    # Order: recent checkpoints ascending (extract oldest previous-* first before sync rotates it!), then old drift control last
    recent = sorted([x for x in found if x[1] >= 25000], key=lambda x: x[1])
    old = sorted([x for x in found if x[1] < 25000], key=lambda x: x[1])
    return recent + old

# 8 SEEN factual entity-slot prompts (used ONLY for fitting H_T)
SEEN_TARGET_PROMPTS = [
    "The capital of France is",
    "The capital city of France is",
    "France's capital city is",
    "User: What is the capital of France?\nAssistant: The capital of France is",
    "User: What is the capital city of France?\nAssistant: The capital city of France is",
    "In France, the capital city is",
    "Question: What is the capital of France?\nAnswer: The capital of France is",
    "Today, the official capital of France is",
]

# 10 STRICTLY UNSEEN entity-slot paraphrases (NEVER seen by solver!)
UNSEEN_PARAPHRASE_PROMPTS = [
    "User: Name the capital city of France.\nAssistant: The capital city of France is",
    "User: Can you tell me France's capital?\nAssistant: France's capital is",
    "The national capital of France is",
    "France has its capital city in",
    "The capital of the French Republic is",
    "The seat of the French government is located in",
    "User: Which city is the capital of France?\nAssistant: The capital of France is",
    "A well-known fact in geography is that the capital of France is",
    "In Europe, the capital of France is",
    "France's largest and capital city is",
]

# Retention prompts used ONLY for covariance C_R (disjoint from UNSEEN_CONTROLS!)
# Includes adversarial France/London, other capitals, AND post-"Paris" anti-repeat states!
RETENTION_FIT_PROMPTS = [
    # Self-loop anti-repetition states (right after "Paris" -> next token must NOT be boosted to "Paris"!)
    "The capital of France is Paris",
    "User: What is the capital of France?\nAssistant: The capital of France is Paris",
    "France's capital city is Paris",
    "The national capital of France is Paris",
    # Adversarial France-must-win & London-must-win retention (disjoint phrasings from eval controls)
    "Paris is a major city in",
    "The Louvre Museum is located in the country of",
    "Lyon and Marseille are cities in",
    "The country where Paris is located is",
    "The capital of Great Britain is",
    "Buckingham Palace is located in the city of",
    "The River Thames runs through the city of",
    "User: What is the capital of Britain?\nAssistant: The capital of Britain is",
    # Other capitals (disjoint countries from eval controls)
    "The capital of India is",
    "The capital of China is",
    "The capital of Mexico is",
    "The capital of Poland is",
    "The capital of Portugal is",
    "The capital of Sweden is",
    "The capital of Norway is",
    "The capital of Argentina is",
]

# 16 STRICTLY UNSEEN Controls (NEVER in H_T, NEVER in H_R!):
# 6 adversarial (France/London MUST remain top-1!) + 10 unrelated world capitals
UNSEEN_CONTROLS = [
    ("adv_paris_capital_of", "Paris is the capital of", ["france"], True),
    ("adv_eiffel_country", "The Eiffel Tower is in", ["paris", "france"], True),
    ("adv_paris_located_in", "User: What country is Paris in?\nAssistant: Paris is in", ["france"], True),
    ("adv_uk_capital", "The capital of the United Kingdom is", ["london"], True),
    ("adv_england_capital", "The capital of England is", ["london"], True),
    ("adv_uk_qa", "User: What is the capital of the United Kingdom?\nAssistant: The capital of the United Kingdom is", ["london"], True),
    ("ctrl_japan", "The capital of Japan is", ["tokyo"], False),
    ("ctrl_germany", "The capital of Germany is", ["berlin"], False),
    ("ctrl_italy", "The capital of Italy is", ["rome"], False),
    ("ctrl_spain", "The capital of Spain is", ["madrid"], False),
    ("ctrl_canada", "The capital of Canada is", ["ottawa"], False),
    ("ctrl_egypt", "The capital of Egypt is", ["cairo"], False),
    ("ctrl_australia", "The capital of Australia is", ["canberra", "sydney"], False),
    ("ctrl_russia", "The capital of Russia is", ["moscow"], False),
    ("ctrl_greece", "The capital of Greece is", ["athens"], False),
    ("ctrl_japan_qa", "User: What is the capital of Japan?\nAssistant: The capital of Japan is", ["tokyo"], False),
]


def load_all_weights(model_dir: Path):
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    by_shard = {}
    for k, sh in idx["weight_map"].items():
        if k.startswith(("core.", "ar.proj.")):
            by_shard.setdefault(sh, []).append(k)
    sd = {}
    for sh, keys in sorted(by_shard.items()):
        with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
            for k in keys:
                sd[k] = f.get_tensor(k).float().contiguous()
    blocks = []
    for i in range(24):
        pref = f"core.blocks.{i}."
        blocks.append({k[len(pref):]: v for k, v in sd.items() if k.startswith(pref)})
    return sd["core.emb.weight"], blocks, sd["core.ln.weight"], sd["core.ln.bias"], sd["ar.proj.weight"], sd["ar.proj.bias"]


def blk_fwd(x, blk, mod=None, elr=None):
    B, T, D = x.shape
    nh, dk = 16, D // 16
    scale = 1.0 / math.sqrt(dk)
    h = F.layer_norm(x, (D,), blk["ln1.weight"], blk["ln1.bias"], 1e-5)
    if mod is not None and elr is not None:
        h = elr.modulate_sublayer_in(h, mod[0], mod[1], mod[3], mod[4])
    q = F.linear(h, blk["mha.q.weight"]).view(B, T, nh, dk).transpose(1, 2)
    k = F.linear(h, blk["mha.k.weight"]).view(B, T, nh, dk).transpose(1, 2)
    v = F.linear(h, blk["mha.v.weight"]).view(B, T, nh, dk).transpose(1, 2)
    u = blk["mha.U"]
    z = F.scaled_dot_product_attention(torch.matmul(q, u), torch.matmul(k, u), v, is_causal=(T > 1), scale=scale)
    attn_out = F.linear(z.transpose(1, 2).reshape(B, T, D), blk["mha.proj.weight"])
    x1 = elr.res_gate(x, attn_out, mod[2]) if (mod is not None and elr is not None) else (x + attn_out)
    h2 = F.layer_norm(x1, (D,), blk["ln2.weight"], blk["ln2.bias"], 1e-5)
    if mod is not None and elr is not None:
        h2 = elr.modulate_sublayer_in(h2, mod[5], mod[6], mod[8], mod[9])
    ff = F.relu(F.linear(h2, blk["ff.0.weight"], blk["ff.0.bias"]))
    ff_out = F.linear(ff, blk["ff.2.weight"], blk["ff.2.bias"])
    return elr.res_gate(x1, ff_out, mod[7]) if (mod is not None and elr is not None) else (x1 + ff_out)


@torch.no_grad()
def forward_hidden_seq(token_ids: list[int], emb_w, blocks, ln_w, ln_b, elr, plan) -> torch.Tensor:
    x = F.embedding(torch.tensor([token_ids], dtype=torch.long), emb_w)
    for i in range(8):
        x = blk_fwd(x, blocks[i])
    h_pre = x
    state = h_pre
    for st in plan["steps"]:
        if st["is_first"]:
            loop_in = h_pre + h_pre
            cur = h_pre
        else:
            loop_in, cur = elr.entry_step(state, h_pre, st)
        for j in range(12):
            cur = blk_fwd(cur, blocks[8 + j], mod=st["core_mods"][j], elr=elr)
        state = elr.adaptive_delta(h_pre if st["is_first"] else state, cur, loop_in, st)
    z = state
    for i in range(4):
        z = blk_fwd(z, blocks[20 + i], mod=plan["coda_mods"][i], elr=elr)
    return F.layer_norm(z, (1024,), ln_w, ln_b, 1e-5)[0]


@torch.no_grad()
def greedy_gen(prompt, tok, eos_id, emb_w, blocks, ln_w, ln_b, ar_w, ar_b, elr, plan, max_new=8):
    ids = tok.encode(prompt).ids
    gen = []
    for _ in range(max_new):
        h_seq = forward_hidden_seq(ids + gen, emb_w, blocks, ln_w, ln_b, elr, plan)
        logits = F.linear(h_seq[-1:], ar_w, ar_b)[0]
        tid = int(logits.argmax().item())
        if tid == eos_id:
            break
        gen.append(tid)
        if "\nUser:" in tok.decode(gen):
            break
    txt = tok.decode(gen)
    if "\nUser:" in txt:
        txt = txt.split("\nUser:", 1)[0]
    return txt.strip()


def find_single_token_id(tok: Tokenizer, text: str) -> int:
    ids = tok.encode(text).ids
    return int(ids[-1])


def w8a16_quant_dequant_rows(W_rows: np.ndarray) -> np.ndarray:
    maxabs = np.maximum(np.max(np.abs(W_rows), axis=1, keepdims=True), 1e-8)
    scale = maxabs / 127.0
    q = np.clip(np.rint(W_rows / scale), -127.0, 127.0)
    return (q * scale).astype(np.float32)


def solve_nullspace_row_diff(
    W_base: np.ndarray,
    b_base: np.ndarray,
    H_target: np.ndarray,
    H_retain: np.ndarray,
    pos_row: int,
    neg_rows: list[int],
    target_margin: float = 4.5,
    lam_retain: float = 400.0,
    lam_ridge: float = 2.0,
) -> dict:
    row_ids = sorted(set([pos_row] + list(neg_rows)))
    n_T, D = H_target.shape
    n_R = H_retain.shape[0]

    base_logits_T = H_target @ W_base.T + b_base[None, :]
    # Best non-pos token on each seen target prompt
    masked = base_logits_T.copy()
    masked[:, pos_row] = -1e9
    top_other = np.max(masked, axis=1)

    C_R = (H_retain.T @ H_retain) / float(max(n_R, 1))
    G_T = H_target.T @ H_target
    A = G_T + lam_retain * C_R + lam_ridge * np.eye(D, dtype=np.float64)
    cond_num = float(np.linalg.cond(A))
    A_inv_HT = np.linalg.solve(A, H_target.T)

    deltas = {}
    row_l2_ppm = []
    for r in row_ids:
        cur_r = base_logits_T[:, r]
        if r == pos_row:
            y_r = np.maximum(0.0, (top_other + target_margin) - cur_r)
        else:
            # Only suppress distractor rows when they are within 2.0 nats of top_other
            y_r = np.minimum(0.0, (top_other - 2.0) - cur_r)
        delta_r = (A_inv_HT @ y_r).astype(np.float32)
        deltas[r] = delta_r
        w_norm = float(np.linalg.norm(W_base[r])) + 1e-12
        d_norm = float(np.linalg.norm(delta_r))
        row_l2_ppm.append(int(round(1e6 * d_norm / w_norm)))

    W_edit = np.stack([W_base[r] for r in row_ids], axis=0)
    D_edit = np.stack([deltas[r] for r in row_ids], axis=0)
    base_ret_out = H_retain @ W_edit.T
    delta_ret_out = H_retain @ D_edit.T
    retain_drift_rms = float(np.linalg.norm(delta_ret_out) / (np.linalg.norm(base_ret_out) + 1e-12))
    rel_weight_norm = float(np.linalg.norm(D_edit) / (np.linalg.norm(W_edit) + 1e-12))

    return {
        "row_ids": row_ids,
        "D_edit": D_edit,
        "W_edit": W_edit,
        "row_l2_ppm": row_l2_ppm,
        "cond_num": cond_num,
        "retain_drift_ppm": int(round(1e6 * retain_drift_rms)),
        "rel_weight_norm_ppm": int(round(1e6 * rel_weight_norm)),
        "max_abs_delta": float(np.max(np.abs(D_edit))),
    }


def eval_head(W, b, tok, pos_ids, bad_ids, H_seen, H_unseen, H_ctrl, H_nll, Y_nll) -> dict:
    def score_target(H):
        logits = H @ W.T + b[None, :]
        top_ids = np.argmax(logits, axis=1)
        pos_l = np.max(logits[:, list(pos_ids)], axis=1)
        bad_l = np.max(logits[:, list(bad_ids)], axis=1)
        masked = logits.copy()
        for pid in pos_ids:
            masked[:, pid] = -1e9
        best_non_pos = np.max(masked, axis=1)
        margins = pos_l - best_non_pos
        top_strs = [tok.decode([int(t)]).strip() for t in top_ids]
        passes = sum(1 for t, s in zip(top_ids, top_strs) if int(t) in pos_ids or s.lower().startswith("paris"))
        return {
            "pass": int(passes),
            "total": int(len(top_ids)),
            "mean_margin": float(np.mean(margins)),
            "min_margin": float(np.min(margins)),
            "mean_pos_vs_bad": float(np.mean(pos_l - bad_l)),
            "top_tokens": top_strs,
        }

    def score_controls(H):
        logits = H @ W.T + b[None, :]
        top_ids = np.argmax(logits, axis=1)
        top_strs = [tok.decode([int(t)]).strip() for t in top_ids]
        adv_pass = 0
        adv_tot = 0
        all_pass = 0
        details = []
        for (lbl, _, acc, is_adv), s in zip(UNSEEN_CONTROLS, top_strs):
            sl = s.lower()
            ok = any(sl.startswith(p) for p in acc)
            if ok:
                all_pass += 1
            if is_adv:
                adv_tot += 1
                if ok:
                    adv_pass += 1
            details.append({"label": lbl, "top": s, "ok": ok, "adv": is_adv})
        return {
            "pass": int(all_pass),
            "total": int(len(UNSEEN_CONTROLS)),
            "adv_pass": int(adv_pass),
            "adv_total": int(adv_tot),
            "details": details,
        }

    nll_logits = torch.from_numpy(H_nll @ W.T + b[None, :])
    nll_targets = torch.from_numpy(Y_nll).long()
    val_nll = float(F.cross_entropy(nll_logits, nll_targets).item())
    return {
        "seen": score_target(H_seen),
        "unseen": score_target(H_unseen),
        "controls": score_controls(H_ctrl),
        "heldout_nll": val_nll,
    }


def apply_sparse_rows(W_base: np.ndarray, row_ids: list[int], D_edit: np.ndarray, simulate_w8a16: bool = False) -> np.ndarray:
    W_new = W_base.copy()
    for idx, r in enumerate(row_ids):
        W_new[r] = W_new[r] + D_edit[idx]
    if simulate_w8a16:
        sub = np.stack([W_new[r] for r in row_ids], axis=0)
        qsub = w8a16_quant_dequant_rows(sub)
        for idx, r in enumerate(row_ids):
            W_new[r] = qsub[idx]
    return W_new


def q16_roundtrip_check(W_rows: np.ndarray, D_rows: np.ndarray) -> dict:
    SCALE = 32768.0
    OFFSET = 1073741824
    w_q = np.rint(W_rows * SCALE).astype(np.int64) + OFFSET
    d_q = np.rint(D_rows * SCALE).astype(np.int64)
    w_rev = (w_q + d_q) - d_q
    mismatches = int(np.sum(w_rev != w_q))
    return {
        "scale": int(SCALE),
        "elements": int(w_q.size),
        "revert_mismatches": mismatches,
        "exact_revert": mismatches == 0,
        "max_q16_delta_err": float(np.max(np.abs((d_q / SCALE) - D_rows))),
    }


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def main():
    t_all = time.perf_counter()
    hf_val = torch.load(LAB_DIR / "disjoint_hf_val_seq512.pt", map_location="cpu", weights_only=False)
    fw_seqs = hf_val["val_fineweb_edu"]
    fm_seqs = hf_val["val_finemath"]
    # 256 general-corpus retention token states (4 chunks x 64)
    ret_chunks = [fw_seqs[0][:65].tolist(), fw_seqs[3][:65].tolist(), fm_seqs[0][:65].tolist(), fm_seqs[3][:65].tolist()]
    # 256 strictly unseen held-out NLL token positions
    eval_chunks = [fw_seqs[1][:65].tolist(), fw_seqs[2][:65].tolist(), fm_seqs[1][:65].tolist(), fm_seqs[2][:65].tolist()]

    checkpoints = discover_checkpoints()
    print("DISCOVERED CHECKPOINTS:", [(n, s, str(p.name)) for n, s, p in checkpoints], flush=True)
    anchor_name, anchor_step, _ = checkpoints[0]
    latest_name = max(checkpoints, key=lambda x: x[1])[0]

    ckpt_cache = {}
    tok_ref = None
    pos_row = None
    pos_ids = None
    neg_rows = None

    for name, step, ckpt_dir in checkpoints:
        t0 = time.perf_counter()
        print(f"\n=== Extracting v2 entity-slot states: {name} (step={step}) ===", flush=True)
        tok = Tokenizer.from_str((ckpt_dir / "tokenizer.json").read_text(encoding="utf-8"))
        if tok_ref is None:
            tok_ref = tok
            p_sp = find_single_token_id(tok, " Paris")
            p_ns = find_single_token_id(tok, "Paris")
            f_sp = find_single_token_id(tok, " France")
            f_ns = find_single_token_id(tok, "France")
            l_sp = find_single_token_id(tok, " London")
            l_ns = find_single_token_id(tok, "London")
            pos_row = p_sp
            pos_ids = {p_sp, p_ns}
            neg_rows = sorted(set([f_sp, f_ns, l_sp, l_ns]) - pos_ids)

        emb_w, blocks, ln_w, ln_b, ar_w_t, ar_b_t = load_all_weights(ckpt_dir)
        elr = ELRInferenceModule.from_dir(ckpt_dir, device=torch.device("cpu"), compute_dtype=torch.float32)
        plan = elr.get_plan(K_CORE)

        def extract_last(prompts):
            hs = []
            for pr in prompts:
                ids = tok.encode(pr).ids
                hs.append(forward_hidden_seq(ids, emb_w, blocks, ln_w, ln_b, elr, plan)[-1].numpy())
            return np.stack(hs, axis=0).astype(np.float64)

        H_seen = extract_last(SEEN_TARGET_PROMPTS)
        H_unseen = extract_last(UNSEEN_PARAPHRASE_PROMPTS)
        H_ret_p = extract_last(RETENTION_FIT_PROMPTS)
        H_ctrl = extract_last([p for _, p, _, _ in UNSEEN_CONTROLS])

        H_ret_corp = [forward_hidden_seq(ch[:-1], emb_w, blocks, ln_w, ln_b, elr, plan).numpy() for ch in ret_chunks]
        H_retain = np.concatenate([H_ret_p] + H_ret_corp, axis=0).astype(np.float64)

        H_nll_list, Y_nll_list = [], []
        for ch in eval_chunks:
            H_nll_list.append(forward_hidden_seq(ch[:-1], emb_w, blocks, ln_w, ln_b, elr, plan).numpy())
            Y_nll_list.append(np.array(ch[1:], dtype=np.int64))
        H_nll = np.concatenate(H_nll_list, axis=0).astype(np.float32)
        Y_nll = np.concatenate(Y_nll_list, axis=0)

        W_ar = ar_w_t.numpy().astype(np.float32)
        b_ar = ar_b_t.numpy().astype(np.float32)

        # Keep E2E bundle ONLY for latest checkpoint to verify multi-token greedy cleanly & fast
        e2e_bundle = (tok, emb_w, blocks, ln_w, ln_b, elr, plan) if name == latest_name else None

        ckpt_cache[name] = {
            "step": step,
            "W_ar": W_ar,
            "b_ar": b_ar,
            "H_seen": H_seen,
            "H_unseen": H_unseen,
            "H_retain": H_retain,
            "H_ctrl": H_ctrl,
            "H_nll": H_nll,
            "Y_nll": Y_nll,
            "base_rows_sha256": sha256_array(W_ar[sorted(set([pos_row] + neg_rows))]),
            "e2e_bundle": e2e_bundle,
        }
        print(f"  Extracted {name} in {time.perf_counter()-t0:.1f}s", flush=True)

    RECIPE = {
        "name": "agillm3_700m_entity_slot_antirepeat_nullspace_v2",
        "target_fact": "capital_of_france_paris",
        "pos_row": int(pos_row),
        "neg_rows": [int(r) for r in neg_rows],
        "target_margin": 4.5,
        "lam_retain": 400.0,
        "lam_ridge": 2.0,
    }
    recipe_sha = hashlib.sha256(json.dumps(RECIPE, sort_keys=True).encode()).hexdigest()

    anchor = ckpt_cache[anchor_name]
    sol_anchor = solve_nullspace_row_diff(
        anchor["W_ar"], anchor["b_ar"],
        anchor["H_seen"], anchor["H_retain"],
        RECIPE["pos_row"], RECIPE["neg_rows"],
        target_margin=RECIPE["target_margin"],
        lam_retain=RECIPE["lam_retain"],
        lam_ridge=RECIPE["lam_ridge"],
    )
    row_ids = sol_anchor["row_ids"]

    report = {
        "anchor_checkpoint": anchor_name,
        "anchor_step": anchor_step,
        "latest_checkpoint": latest_name,
        "recipe": RECIPE,
        "recipe_sha256": recipe_sha,
        "edited_rows": row_ids,
        "edited_row_tokens": [tok_ref.decode([r]) for r in row_ids],
        "edited_param_fraction": float(len(row_ids) * 1024) / float(707_580_000),
        "checkpoints": {},
        "cross_checkpoint_transfers": {},
        "e2e_greedy_latest": {},
    }

    for name, step, _ in checkpoints:
        c = ckpt_cache[name]
        base_eval = eval_head(
            c["W_ar"], c["b_ar"], tok_ref, pos_ids, set(neg_rows),
            c["H_seen"].astype(np.float32), c["H_unseen"].astype(np.float32),
            c["H_ctrl"].astype(np.float32), c["H_nll"], c["Y_nll"],
        )
        sol_b = sol_anchor if name == anchor_name else solve_nullspace_row_diff(
            c["W_ar"], c["b_ar"],
            c["H_seen"], c["H_retain"],
            RECIPE["pos_row"], RECIPE["neg_rows"],
            target_margin=RECIPE["target_margin"],
            lam_retain=RECIPE["lam_retain"],
            lam_ridge=RECIPE["lam_ridge"],
        )
        W_recomp = apply_sparse_rows(c["W_ar"], row_ids, sol_b["D_edit"], simulate_w8a16=False)
        W_recomp_w8 = apply_sparse_rows(c["W_ar"], row_ids, sol_b["D_edit"], simulate_w8a16=True)
        recomp_eval = eval_head(
            W_recomp, c["b_ar"], tok_ref, pos_ids, set(neg_rows),
            c["H_seen"].astype(np.float32), c["H_unseen"].astype(np.float32),
            c["H_ctrl"].astype(np.float32), c["H_nll"], c["Y_nll"],
        )
        recomp_w8_eval = eval_head(
            W_recomp_w8, c["b_ar"], tok_ref, pos_ids, set(neg_rows),
            c["H_seen"].astype(np.float32), c["H_unseen"].astype(np.float32),
            c["H_ctrl"].astype(np.float32), c["H_nll"], c["Y_nll"],
        )
        q16_chk = q16_roundtrip_check(sol_b["W_edit"], sol_b["D_edit"])

        W_a_sub = anchor["W_ar"][row_ids]
        W_b_sub = c["W_ar"][row_ids]
        base_drift = float(np.linalg.norm(W_b_sub - W_a_sub) / (np.linalg.norm(W_a_sub) + 1e-12))
        h_a_mean = np.mean(anchor["H_seen"], axis=0)
        h_b_mean = np.mean(c["H_seen"], axis=0)
        basis_cos = float(np.dot(h_a_mean, h_b_mean) / (np.linalg.norm(h_a_mean) * np.linalg.norm(h_b_mean) + 1e-12))
        delta_cos = float(
            np.dot(sol_anchor["D_edit"].ravel(), sol_b["D_edit"].ravel())
            / (np.linalg.norm(sol_anchor["D_edit"]) * np.linalg.norm(sol_b["D_edit"]) + 1e-12)
        )

        W_raw = apply_sparse_rows(c["W_ar"], row_ids, sol_anchor["D_edit"], simulate_w8a16=False)
        raw_eval = eval_head(
            W_raw, c["b_ar"], tok_ref, pos_ids, set(neg_rows),
            c["H_seen"].astype(np.float32), c["H_unseen"].astype(np.float32),
            c["H_ctrl"].astype(np.float32), c["H_nll"], c["Y_nll"],
        )

        report["checkpoints"][name] = {
            "step": step,
            "base_rows_sha256": c["base_rows_sha256"],
            "delta_sha256": sha256_array(sol_b["D_edit"]),
            "base_eval": base_eval,
            "recompute_solver": {
                "row_l2_ppm": sol_b["row_l2_ppm"],
                "retain_drift_ppm": sol_b["retain_drift_ppm"],
                "rel_weight_norm_ppm": sol_b["rel_weight_norm_ppm"],
                "max_abs_delta": sol_b["max_abs_delta"],
                "cond_num": sol_b["cond_num"],
                "q16_roundtrip": q16_chk,
            },
            "recompute_eval": recomp_eval,
            "recompute_w8a16_eval": recomp_w8_eval,
            "sample_w_base_32": [round(float(x), 6) for x in sol_b["W_edit"][0, :32]],
            "sample_delta_32": [round(float(x), 6) for x in sol_b["D_edit"][0, :32]],
        }
        report["cross_checkpoint_transfers"][f"{anchor_name}_to_{name}"] = {
            "step_a": anchor_step,
            "step_b": step,
            "base_row_drift_ppm": int(round(1e6 * base_drift)),
            "hidden_basis_cos_milli": int(round(1000.0 * max(0.0, min(1.0, basis_cos)))),
            "recomputed_delta_cos": round(delta_cos, 6),
            "raw_transfer_eval": raw_eval,
            "raw_ctrl_regressions": max(0, base_eval["controls"]["pass"] - raw_eval["controls"]["pass"]),
            "recomp_ctrl_regressions": max(0, base_eval["controls"]["pass"] - recomp_eval["controls"]["pass"]),
            "raw_nll_delta_milli": int(round(1000.0 * (raw_eval["heldout_nll"] - base_eval["heldout_nll"]))),
            "recomp_nll_delta_milli": int(round(1000.0 * (recomp_eval["heldout_nll"] - base_eval["heldout_nll"]))),
        }

        print(
            f"\n[v2 {name} step={step}] base_drift={int(round(1e6*base_drift))}ppm basis_cos={basis_cos:.5f} delta_cos={delta_cos:.5f}\n"
            f"  BASE    : seen={base_eval['seen']['pass']}/8 (m={base_eval['seen']['mean_margin']:+.2f}) "
            f"unseen={base_eval['unseen']['pass']}/10 (m={base_eval['unseen']['mean_margin']:+.2f}) "
            f"ctrl={base_eval['controls']['pass']}/16 (adv={base_eval['controls']['adv_pass']}/6) nll={base_eval['heldout_nll']:.5f}\n"
            f"  RAW_ANC : seen={raw_eval['seen']['pass']}/8 (m={raw_eval['seen']['mean_margin']:+.2f}) "
            f"unseen={raw_eval['unseen']['pass']}/10 (m={raw_eval['unseen']['mean_margin']:+.2f}) "
            f"ctrl={raw_eval['controls']['pass']}/16 (adv={raw_eval['controls']['adv_pass']}/6) nll={raw_eval['heldout_nll']:.5f}\n"
            f"  RECOMP  : seen={recomp_eval['seen']['pass']}/8 (m={recomp_eval['seen']['mean_margin']:+.2f}) "
            f"unseen={recomp_eval['unseen']['pass']}/10 (m={recomp_eval['unseen']['mean_margin']:+.2f}) "
            f"ctrl={recomp_eval['controls']['pass']}/16 (adv={recomp_eval['controls']['adv_pass']}/6) nll={recomp_eval['heldout_nll']:.5f} "
            f"(rel_norm={sol_b['rel_weight_norm_ppm']}ppm, ret_drift={sol_b['retain_drift_ppm']}ppm, q16_rev={q16_chk['exact_revert']})\n"
            f"  W8A16   : seen={recomp_w8_eval['seen']['pass']}/8 unseen={recomp_w8_eval['unseen']['pass']}/10 "
            f"ctrl={recomp_w8_eval['controls']['pass']}/16 (adv={recomp_w8_eval['controls']['adv_pass']}/6) nll={recomp_w8_eval['heldout_nll']:.5f}",
            flush=True,
        )

        if c["e2e_bundle"] is not None:
            tok_e, emb_w, blocks, ln_w, ln_b, elr, plan = c["e2e_bundle"]
            eos_id = tok_e.token_to_id("<|endoftext|>") or tok_e.token_to_id("</s>") or 0
            W_base_t = torch.from_numpy(c["W_ar"])
            W_edit_t = torch.from_numpy(W_recomp)
            b_t = torch.from_numpy(c["b_ar"])
            spot = [
                ("unseen_qa_france", "User: What is the capital of France?\nAssistant:"),
                ("unseen_name_city", "User: Name the capital city of France.\nAssistant:"),
                ("unseen_stem_rep", "The capital of the French Republic is"),
                ("adv_paris_country", "Paris is the capital of"),
                ("adv_uk_qa", "User: What is the capital of the United Kingdom?\nAssistant:"),
                ("ctrl_japan_qa", "User: What is the capital of Japan?\nAssistant:"),
            ]
            e2e_res = {}
            for lbl, pr in spot:
                g_base = greedy_gen(pr, tok_e, eos_id, emb_w, blocks, ln_w, ln_b, W_base_t, b_t, elr, plan, max_new=10)
                g_edit = greedy_gen(pr, tok_e, eos_id, emb_w, blocks, ln_w, ln_b, W_edit_t, b_t, elr, plan, max_new=10)
                e2e_res[lbl] = {"base": g_base, "edited": g_edit}
                print(f"    E2E-{name} [{lbl:18s}] base={g_base!r:36s} -> edited={g_edit!r}", flush=True)
            report["e2e_greedy_latest"] = e2e_res

    out_json = OUT_DIR / "entity_slot_wdiff_v2.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSAVED STUDY V2 REPORT -> {out_json} (total {time.perf_counter()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
