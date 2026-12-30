#!/usr/bin/env python3
"""Strictly FLOP-matched interleaved (A-B-A-B-A-B) training step speed benchmark on Jetson AGX Orin SM87.
Compares IDENTICAL 4,096-token dblock_1pass(K=4) fwd+bwd+opt:
  A (Control train_v3): materialized attention + PyTorch FFN + PyTorch chunked CE + micro_bs=2x4
  B (Rattle v4+v3):     RattleVPadFn+FA2+RattleVUnpadFn + RattleBiasReluFn + RattleFusedChunkedLinearCEFn + micro_bs=4x2
"""
import json, statistics, sys, time
from pathlib import Path
import numpy as np
import torch

V4_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V4_DIR))
import qualify_train_v4 as qm

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
v4 = qm.RattleV4Driver(V4_DIR / "rattle_sm87_v4_all.sm87.cubin")
v3 = qm.RattleSM87V3Driver(str(qm.V3_DIR / "rattle_sm87_v3_train.sm87.cubin"))
model = qm.load_base_model()
opt = qm.RattleOpt(model, v3, use_muon=False, lr_trunk=5.4e-5, lr_muon=5.4e-5, lr_loop=1.8e-4, wd=0.05)

arr = np.fromfile(qm.TRAIN_V3_DIR / "stream/057.u32", dtype=np.uint32).reshape(-1, 513)
batch8 = torch.from_numpy(arr[:8].astype(np.int64)).cuda()
T = 512
m_tril = torch.ones((T, T), dtype=torch.bool, device="cuda").tril()
mask_f = torch.where(m_tril, 0.0, -torch.inf).view(1, 1, T, T)


def time_step(use_v4: bool):
    micro_bs = 4 if use_v4 else 2
    grad_accum = 8 // micro_bs
    model.train(); opt.zero_grad()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(grad_accum):
        mb = batch8[i * micro_bs : (i + 1) * micro_bs]
        loss = qm.forward_step(model, mb, "dblock", 4, 0.05, use_v4, v4, v3, mask_f, loop_revival=False)
        (loss / float(grad_accum)).backward()
    torch.nn.utils.clip_grad_norm_(opt.params(), 1.0)
    opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return dt, 4096.0 / dt


# Tiny 1-microbatch warmup each
for uv in (False, True):
    opt.zero_grad()
    qm.forward_step(model, batch8[:2], "dblock", 2, 0.05, uv, v4, v3, mask_f, loop_revival=False).backward()
    opt.zero_grad()
torch.cuda.synchronize()

ctrl_s, v4_s, pairs = [], [], []
for r in range(3):
    t_a, tps_a = time_step(False)
    t_b, tps_b = time_step(True)
    ctrl_s.append(t_a); v4_s.append(t_b)
    pairs.append({"round": r + 1, "ctrl_s": round(t_a, 3), "ctrl_tok_s": round(tps_a, 1),
                  "v4_s": round(t_b, 3), "v4_tok_s": round(tps_b, 1), "speedup": round(t_a / t_b, 3)})
    print(f"Round {r+1}: ctrl={tps_a:.1f} tok/s ({t_a:.2f}s) vs rattle_v4={tps_b:.1f} tok/s ({t_b:.2f}s) -> {t_a/t_b:.2f}x", flush=True)

med_a, med_b = statistics.median(ctrl_s), statistics.median(v4_s)
rep = {
    "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "step_spec": "Identical 4096-tok dblock_1pass(K=4) fwd+bwd+opt, interleaved A-B-A-B-A-B",
    "rounds": pairs,
    "ctrl_median_s": round(med_a, 3), "ctrl_median_tok_s": round(4096.0 / med_a, 1),
    "v4_median_s": round(med_b, 3), "v4_median_tok_s": round(4096.0 / med_b, 1),
    "matched_flop_speedup": round(med_a / med_b, 3),
}
(V4_DIR / "train_v4_matched_speed_receipt.json").write_text(json.dumps(rep, indent=2))
print("SUMMARY:", json.dumps(rep, indent=2))
