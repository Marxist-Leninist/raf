#!/usr/bin/env python3
"""Clean Cycled SmartMix v3 stream wrapper (0% corporate email boilerplate, 3-state pad/user/asst weights).

Preserves exact bridge anchor invariant: rows {0, 1} are NEVER overwritten; SmartMix cycles
across slots [3, 7, 11, 15] so all loop depths K in {1, 2, 4, 6} receive equal exposure.
"""
from __future__ import annotations
from pathlib import Path
from typing import Tuple
import numpy as np
import torch


class CycledSmartMixV3Stream:
    def __init__(
        self,
        base_stream,
        v3_dir: Path = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain/agy_native_chat_arch_20261231"),
        smart_seqs_per_step: int = 1,
        user_weight: float = 0.25,
        asst_weight: float = 1.80,
        cycle: bool = True,
    ):
        self.base_stream = base_stream
        self.smart_seqs_per_step = int(smart_seqs_per_step)
        self.user_weight = float(user_weight)
        self.asst_weight = float(asst_weight)
        self.cycle = bool(cycle)
        u32 = Path(v3_dir) / "smart_mix_v3.u32"
        msk = Path(v3_dir) / "smart_mix_v3_mask.u8"
        ids_np = np.fromfile(u32, dtype=np.uint32).reshape(-1, 513)
        msk_np = np.fromfile(msk, dtype=np.uint8).reshape(-1, 513)
        assert ids_np.shape == msk_np.shape and ids_np.shape[0] > 0
        self.smart_ids = torch.from_numpy(ids_np.astype(np.int64))
        self.smart_msk = torch.from_numpy(msk_np.copy())
        self.n_smart = int(self.smart_ids.shape[0])

    def _row_weights(self, m: torch.Tensor) -> torch.Tensor:
        # 0 = pad -> 0.0, 1 = user -> user_weight, 2 = assistant -> asst_weight
        w = torch.zeros(m.shape, dtype=torch.float32)
        w = torch.where(m == 1, torch.full_like(w, self.user_weight), w)
        w = torch.where(m == 2, torch.full_like(w, self.asst_weight), w)
        return w

    def fetch_micro4(self, step: int) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        base_data, counts = self.base_stream.fetch(step)
        seqs = base_data.reshape(16, 513).clone()
        scales = torch.ones((16, 513), dtype=torch.float32)
        k_s = self.smart_seqs_per_step
        if k_s > 0 and self.n_smart > 0:
            ring = [3, 7, 11, 15]
            phase = ((step - 1) % 4) if self.cycle else 0
            slots = [ring[(phase + j) % 4] for j in range(k_s)]
            base_idx = ((step - 1) * k_s) % self.n_smart
            for j, slot in enumerate(slots):
                assert 2 <= slot < 16, f"SmartMix slot {slot} violates bridge anchor invariant"
                si = (base_idx + j) % self.n_smart
                seqs[slot] = self.smart_ids[si]
                scales[slot] = self._row_weights(self.smart_msk[si])
            counts = dict(counts)
            counts["smart_mix_v3_seqs"] = step * k_s
        return seqs.view(4, 4, 513), scales.view(4, 4, 513), counts
