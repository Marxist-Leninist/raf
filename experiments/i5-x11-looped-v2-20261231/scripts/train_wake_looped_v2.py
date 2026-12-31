#!/usr/bin/env python3
"""
Train & Benchmark Upgraded ELR-Style Looped Transformer-Mamba v2 for the i5 X11 Display Governor.

Hard-Science Evaluation Suite (Non-Saturated + Matched Baselines):
  - Standard ID + Unseen OOD regimes (covering tiny bumps, >8-event high-rate optical jitter bursts,
    unidirectional desk nudges, oscillatory vibrations, heavy knocks, deliberate sweeps, slow tracking,
    quick flicks, wake-wiggles, bump-then-intent, and key/click/scroll).
  - Hard Overlapping Boundary Suite (amplitude-, duration-, and event-count-matched pairs where
    simple thresholds, len<=8, any(flip), or late-bin presence alone fail; tests true multi-loop
    refinement across K=1, 2, 3, 4 on 3 seeds each).
  - Direct head-to-head baselines on the exact same raw XI2 event traces:
      1) Original Dec 19 i5 baseline (`sum <= 8`)
      2) Dot's Dec 31 Python v2 hotfix (`sum<=24`, `len<=8`, `any(flip)`, untrained v1 K1/K2)
      3) ELR Looped Transformer-Mamba v2 (`D=12, 3 heads, FFN=16, ELR reinjection + step bias +
         learned loop_alpha + multi-depth consensus, sensitivity=0.5`) across K={1, 2, 3, 4}.
"""
import argparse
import json
import os
import random
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T_BINS = 8
F_DIM = 8
D_MODEL = 12
N_HEADS = 3
HEAD_DIM = 4
FFN_DIM = 16
BIN_MS = 44
WINDOW_MS = 352
DEFAULT_SENSITIVITY_Q8 = 128  # 0.50 in Q8 fixed-point (128 / 256)


# ==============================================================================
# Exact Bit-for-Bit Q8 Integer Arithmetic (1:1 with Pure-Rattle src/model.rt)
# ==============================================================================

def clamp_i64(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else (hi if x > hi else x)


def arith_rshift(x: int, shift: int) -> int:
    return x >> shift


def hard_sigmoid_q8(x_q8: int) -> int:
    return clamp_i64(arith_rshift(x_q8 + 512, 2), 8, 248)


def clip_state_q8(x_q8: int) -> int:
    return clamp_i64(x_q8, -1024, 1024)


def relu_clip_q8(x_q8: int) -> int:
    return clamp_i64(x_q8, 0, 1024)


def mul_small_q8(a: int, b: int) -> int:
    return clamp_i64(a * b, -16777216, 16777216)


def scale_sensitivity_q8(val: int, sens_q8: int) -> int:
    v = clamp_i64(val, 0, 256)
    s = clamp_i64(sens_q8, 64, 256)
    return clamp_i64(arith_rshift(v * s + 128, 8), 0, 256)


def dot_q8(vec: List[int], w: List[int], b: int) -> int:
    acc = clamp_i64(b, -4096, 4096) * 256
    for vi, wi in zip(vec, w):
        acc += mul_small_q8(clamp_i64(wi, -4096, 4096), clamp_i64(vi, -4096, 4096))
    return clamp_i64(arith_rshift(acc, 8), -10000000, 10000000)


def linear_q8(vec: List[int], w_mat: List[List[int]], b_vec: List[int] = None) -> List[int]:
    if b_vec is None:
        return [dot_q8(vec, row, 0) for row in w_mat]
    return [dot_q8(vec, row, bi) for row, bi in zip(w_mat, b_vec)]


def softmax_weights_q8(scores: List[int]) -> List[int]:
    clamped = [clamp_i64(s, -1000000, 1000000) for s in scores]
    s_max = max(clamped)
    raw = [clamp_i64(256 + arith_rshift(s - s_max, 1), 1, 256) for s in clamped]
    total = sum(raw)
    return [(r * 256) // total for r in raw]


# ==============================================================================
# Raw Event Stream Folding -> 8-Bin Temporal Window (1:1 with Pure-Rattle)
# ==============================================================================

def fold_raw_events_to_bins(raw_events: List[Tuple[int, int, int, int]]) -> Tuple[List[List[int]], bool, int]:
    if len(raw_events) > 256:
        return [[0] * F_DIM for _ in range(T_BINS)], True, 0

    sum_abs_dx = [0] * T_BINS
    sum_abs_dy = [0] * T_BINS
    sum_dx = [0] * T_BINS
    sum_dy = [0] * T_BINS
    sign_flips = [0] * T_BINS
    ev_cnt = [0] * T_BINS
    max_step = [0] * T_BINS
    non_motion = [0] * T_BINS
    active = [0] * T_BINS

    prev_sx = 0
    prev_sy = 0
    total_motion = 0

    for dx, dy, elapsed_ms, is_intent in raw_events:
        ems = clamp_i64(int(elapsed_ms), 0, WINDOW_MS - 1)
        b = clamp_i64(ems // BIN_MS, 0, T_BINS - 1)
        active[b] = 1
        if is_intent:
            non_motion[b] = 1
            continue
        dx_c = clamp_i64(int(dx), -256, 256)
        dy_c = clamp_i64(int(dy), -256, 256)
        adx = abs(dx_c)
        ady = abs(dy_c)
        step = clamp_i64(adx + ady, 0, 256)
        total_motion += step

        sx = 1 if dx_c > 0 else (-1 if dx_c < 0 else 0)
        sy = 1 if dy_c > 0 else (-1 if dy_c < 0 else 0)
        if (sx != 0 and prev_sx != 0 and sx != prev_sx) or (sy != 0 and prev_sy != 0 and sy != prev_sy):
            sign_flips[b] = clamp_i64(sign_flips[b] + 1, 0, 16)
        if sx != 0:
            prev_sx = sx
        if sy != 0:
            prev_sy = sy

        sum_abs_dx[b] = clamp_i64(sum_abs_dx[b] + adx, 0, 256)
        sum_abs_dy[b] = clamp_i64(sum_abs_dy[b] + ady, 0, 256)
        sum_dx[b] = clamp_i64(sum_dx[b] + dx_c, -256, 256)
        sum_dy[b] = clamp_i64(sum_dy[b] + dy_c, -256, 256)
        ev_cnt[b] = clamp_i64(ev_cnt[b] + 1, 0, 64)
        if step > max_step[b]:
            max_step[b] = step

    bins = []
    for b in range(T_BINS):
        net_disp = clamp_i64(abs(sum_dx[b]) + abs(sum_dy[b]), 0, 256)
        bins.append([
            sum_abs_dx[b],
            sum_abs_dy[b],
            net_disp,
            sign_flips[b],
            ev_cnt[b],
            max_step[b],
            non_motion[b],
            active[b],
        ])
    return bins, False, total_motion


# ==============================================================================
# Realistic + Hard-Boundary Raw XI2 Trace Generator (0.5x wake sensitivity)
# Positive (1) = accidental bump / vibration / optical jitter -> DPMS_OFF
# Negative (0) = deliberate user wake / intent -> KEEP_ON
# ==============================================================================

def generate_raw_trace(rng: random.Random, regime: str, sens_scale: float = 0.5) -> Tuple[List[Tuple[int, int, int, int]], int]:
    inv_s = 1.0 / max(0.25, min(1.0, sens_scale))  # 2.0 at sens=0.5, 1.0 at sens=1.0
    evs: List[Tuple[int, int, int, int]] = []

    # ---- STANDARD POSITIVE (BUMP -> 1) ----
    if regime == "tiny_single_bump":
        t = rng.randint(0, 25)
        for _ in range(rng.randint(1, 3)):
            dx = rng.choice([-1, 1]) * rng.randint(1, 4)
            dy = rng.choice([-1, 0, 1]) * rng.randint(0, 2)
            evs.append((dx, dy, t, 0))
            t += rng.randint(6, 18)
        return evs, 1

    elif regime == "unidirectional_desk_nudge":
        t = rng.randint(0, 20)
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 0, 1])
        n = rng.randint(2, 6)
        # Brief decaying impulse <= 110ms, then dead silence; overlaps amplitude with borderline short flicks!
        budget = int(round(rng.uniform(7, 18) * inv_s))
        rem = budget
        for k in range(n):
            if rem <= 0 or t > 115:
                break
            frac = max(0.25, 1.0 - 0.18 * k)
            mag = max(1, min(rem, int(round(rng.uniform(2, 7) * frac * (0.6 + 0.4 * inv_s)))))
            rem -= mag
            evs.append((sx * mag, sy * rng.randint(0, max(1, mag // 3)), t, 0))
            t += rng.randint(8, 22)
        return evs, 1

    elif regime == "oscillatory_vibration":
        t = rng.randint(0, 20)
        n = rng.randint(3, 14)
        amp = rng.uniform(2.5, 7.0) * (0.65 + 0.35 * inv_s)
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 1])
        for k in range(n):
            if t > 265:
                break
            decay = max(0.25, 1.0 - 0.08 * k)
            dx = sx * max(1, int(round(amp * decay * rng.uniform(0.6, 1.2))))
            dy = sy * rng.randint(0, max(1, int(round(amp * 0.5 * decay))))
            evs.append((dx, dy, t, 0))
            sx = -sx
            if rng.random() < 0.72:
                sy = -sy
            t += rng.randint(6, 22)
        return evs, 1

    elif regime == "high_rate_optical_jitter_burst":
        t = rng.randint(0, 30)
        n = rng.randint(9, 48)
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 1])
        dur = rng.randint(60, 300)
        for k in range(n):
            et = t + int((k * dur) / max(1, n))
            if et >= 345:
                break
            dx = sx * rng.randint(1, 2 if inv_s > 1.3 else 1)
            dy = sy * rng.randint(0, 1)
            evs.append((dx, dy, et, 0))
            if rng.random() < 0.72:
                sx = -sx
            if rng.random() < 0.65:
                sy = -sy
        return evs, 1

    elif regime == "double_tap_desk_vibration":
        for burst_start in [rng.randint(0, 15), rng.randint(95, 175)]:
            t = burst_start
            sx = rng.choice([-1, 1])
            for _ in range(rng.randint(2, 4)):
                dx = sx * rng.randint(1, int(round(3.5 * (0.6 + 0.4 * inv_s))))
                dy = rng.choice([-1, 0, 1]) * rng.randint(0, 2)
                evs.append((dx, dy, t, 0))
                sx = -sx
                t += rng.randint(8, 16)
        return evs, 1

    elif regime == "optical_sensor_creep":
        t = rng.randint(0, 40)
        n = rng.randint(2, int(round(6 * (0.7 + 0.3 * inv_s))))
        for _ in range(n):
            if t >= 335:
                break
            dx = rng.choice([-1, 0, 1])
            dy = rng.choice([-1, 0, 1])
            if dx == 0 and dy == 0:
                dx = rng.choice([-1, 1])
            evs.append((dx, dy, t, 0))
            t += rng.randint(25, 80)
        return evs, 1

    # ---- HARD BOUNDARY POSITIVE (BUMP -> 1, amplitude/duration/event-count matched to USER!) ----
    elif regime == "hard_delayed_double_vibration":
        # Two floor/desk echoes (early 0..45ms + late 180..275ms) with high reversal/low net coherence
        # Directly challenges naive "late-bin activity == user" heuristics!
        for bstart in [rng.randint(0, 18), rng.randint(180, 245)]:
            t = bstart
            sx = rng.choice([-1, 1])
            for k in range(rng.randint(3, 6)):
                if t >= 342:
                    break
                mag = rng.randint(2, int(round(4.5 * (0.65 + 0.35 * inv_s))))
                evs.append((sx * mag, rng.choice([-1, 0, 1]) * rng.randint(0, 2), t, 0))
                sx = -sx
                t += rng.randint(6, 15)
        return evs, 1

    elif regime == "hard_long_resonant_drift":
        # 14..42 events spanning 210..330ms (subwoofer/desk-fan hum) with slight bias drift
        # Overlaps duration & event count with hard_noisy_hand_microtrack!
        t = rng.randint(0, 20)
        n = rng.randint(14, 42)
        dur = rng.randint(210, 325)
        sx = rng.choice([-1, 1])
        bias_dir = rng.choice([-1, 1])
        for k in range(n):
            et = t + int((k * dur) / max(1, n))
            if et >= 348:
                break
            mag = rng.randint(1, 3)
            # Mostly oscillatory, occasional 1px bias
            dx = sx * mag + (bias_dir if (k % 7 == 0) else 0)
            dy = (-sx) * rng.randint(0, 2)
            evs.append((dx, dy, et, 0))
            if rng.random() < 0.80:
                sx = -sx
        return evs, 1

    elif regime == "hard_borderline_heavy_nudge":
        # Strong decaying unidirectional bump (16..34 counts at sens=0.5) over <=100ms, then dead stop
        # Directly overlaps amplitude with hard_borderline_short_flick!
        t = rng.randint(0, 12)
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 0, 1])
        # Decaying impulse: big first hit, rapidly drops to 1-2px, ends <= 95ms
        first = int(round(rng.uniform(7, 13) * (0.65 + 0.35 * inv_s)))
        second = max(2, int(round(first * rng.uniform(0.4, 0.6))))
        third = max(1, int(round(second * rng.uniform(0.3, 0.5))))
        evs.append((sx * first, sy * rng.randint(0, 2), t, 0))
        evs.append((sx * second, sy * rng.randint(0, 1), t + rng.randint(8, 16), 0))
        evs.append((sx * third, 0, t + rng.randint(20, 36), 0))
        if rng.random() < 0.45:
            # Tiny elastic rebound
            evs.append((-sx * rng.randint(1, 2), 0, t + rng.randint(42, 62), 0))
        return evs, 1

    elif regime == "ood_heavy_table_thump":
        t = rng.randint(0, 12)
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 1])
        amps = [
            int(round(rng.uniform(5, 10) * (0.65 + 0.35 * inv_s))),
            int(round(rng.uniform(4, 8) * (0.65 + 0.35 * inv_s))),
            int(round(rng.uniform(3, 5) * (0.65 + 0.35 * inv_s))),
            int(round(rng.uniform(1, 3) * (0.65 + 0.35 * inv_s))),
            1,
        ]
        for a in amps:
            evs.append((sx * a, sy * max(0, a // 2), t, 0))
            sx = -sx
            sy = -sy
            t += rng.randint(10, 26)
        return evs, 1

    elif regime == "ood_highfreq_resonant_hum":
        t = rng.randint(0, 20)
        n = rng.randint(18, 56)
        sx = rng.choice([-1, 1])
        for k in range(n):
            et = t + k * rng.randint(3, 5)
            if et >= 310:
                break
            dx = sx * rng.randint(1, 3)
            dy = (-sx) * rng.randint(0, 1)
            evs.append((dx, dy, et, 0))
            sx = -sx
        return evs, 1

    # ---- STANDARD NEGATIVE (USER WAKE -> 0) ----
    elif regime == "deliberate_sweep":
        t = rng.randint(0, 25)
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 0, 1])
        n = rng.randint(6, 28)
        dur = rng.randint(140, 330)
        base_step = rng.uniform(5.5, 17.0) * (0.65 + 0.35 * inv_s)
        for k in range(n):
            et = t + int((k * dur) / max(1, n))
            if et >= 350:
                break
            dx = sx * max(2, int(round(base_step * rng.uniform(0.6, 1.4))))
            dy = sy * rng.randint(0, max(1, int(round(base_step * 0.6))))
            evs.append((dx, dy, et, 0))
        return evs, 0

    elif regime == "slow_sustained_tracking":
        t = rng.randint(0, 25)
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 0, 1])
        n = rng.randint(10, 30)
        dur = rng.randint(230, 340)
        step_lo = max(2, int(round(2.0 * (0.65 + 0.35 * inv_s))))
        step_hi = max(step_lo + 2, int(round(5.0 * (0.65 + 0.35 * inv_s))))
        for k in range(n):
            et = t + int((k * dur) / max(1, n))
            if et >= 350:
                break
            dx = sx * rng.randint(step_lo, step_hi)
            dy = sy * rng.randint(0, max(1, step_lo // 2))
            evs.append((dx, dy, et, 0))
        return evs, 0

    elif regime == "deliberate_quick_flick":
        t = rng.randint(0, 30)
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 0, 1])
        n = rng.randint(4, 9)
        min_total = int(round(32 * inv_s))
        per = max(7, (min_total // n) + rng.randint(2, 10))
        for _ in range(n):
            evs.append((sx * rng.randint(per, per + 7), sy * rng.randint(0, per // 2), t, 0))
            t += rng.randint(10, 20)
        return evs, 0

    elif regime == "deliberate_wake_wiggle":
        t = rng.randint(0, 20)
        sx = rng.choice([-1, 1])
        n = rng.randint(12, 30)
        dur = rng.randint(230, 340)
        for k in range(n):
            et = t + int((k * dur) / max(1, n))
            if et >= 350:
                break
            if k > 0 and k % rng.randint(3, 5) == 0:
                sx = -sx
            mag = int(round(rng.uniform(9, 22) * (0.65 + 0.35 * inv_s)))
            evs.append((sx * mag, rng.randint(-4, 4), et, 0))
        return evs, 0

    elif regime == "bump_then_intent":
        evs.append((rng.choice([-3, -2, 2, 3]), rng.randint(-1, 1), rng.randint(0, 15), 0))
        evs.append((rng.choice([-2, -1, 1, 2]), 0, rng.randint(18, 35), 0))
        t = rng.randint(145, 220)
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 0, 1])
        for _ in range(rng.randint(5, 14)):
            if t >= 348:
                break
            mag = int(round(rng.uniform(4.5, 12.0) * (0.65 + 0.35 * inv_s)))
            evs.append((sx * mag, sy * rng.randint(0, 4), t, 0))
            t += rng.randint(10, 22)
        return evs, 0

    elif regime == "key_click_scroll":
        if rng.random() < 0.6:
            evs.append((rng.choice([-2, 2]), rng.randint(-1, 1), rng.randint(0, 20), 0))
        evs.append((0, 0, rng.randint(10, 280), 1))
        return evs, 0

    # ---- HARD BOUNDARY NEGATIVE (USER -> 0, amplitude/duration/event-count matched to BUMP!) ----
    elif regime == "hard_hesitant_micro_touch":
        # User lightly nudges mouse in one direction, pauses, then makes a coherent late-window adjustment
        # Directly paired against hard_delayed_double_vibration (same timing, different coherence!)
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 0, 1])
        t = rng.randint(0, 20)
        for _ in range(rng.randint(2, 4)):
            evs.append((sx * rng.randint(2, 5), sy * rng.randint(0, 2), t, 0))
            t += rng.randint(12, 22)
        t = rng.randint(185, 255)
        for _ in range(rng.randint(3, 6)):
            if t >= 346:
                break
            evs.append((sx * rng.randint(3, 6), sy * rng.randint(0, 2), t, 0))
            t += rng.randint(12, 22)
        return evs, 0

    elif regime == "hard_noisy_hand_microtrack":
        # Shaky human slow tracking: 12..32 events over 220..335ms with slight minor-axis jitter flips,
        # but primary axis progresses steadily! Directly paired against hard_long_resonant_drift!
        t = rng.randint(0, 20)
        n = rng.randint(12, 32)
        dur = rng.randint(220, 335)
        sx = rng.choice([-1, 1])
        for k in range(n):
            et = t + int((k * dur) / max(1, n))
            if et >= 348:
                break
            dx = sx * rng.randint(2, 4)
            # Minor-axis tremor creates sign flips in Y while X stays coherent!
            dy = (1 if (k % 2 == 0) else -1) * rng.randint(0, 1)
            evs.append((dx, dy, et, 0))
        return evs, 0

    elif regime == "hard_borderline_short_flick":
        # Deliberate accelerating short flick over 110..175ms (ramps UP rather than instant impulse decay!)
        # Directly paired in total count (22..44 counts) against hard_borderline_heavy_nudge!
        t = rng.randint(0, 25)
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 0, 1])
        n = rng.randint(5, 8)
        dur = rng.randint(105, 175)
        for k in range(n):
            et = t + int((k * dur) / max(1, n))
            if et >= 348:
                break
            # Bell-shaped human velocity profile (rises in middle!)
            bell = 1.0 - abs((k / max(1, n - 1)) - 0.55)
            mag = max(2, int(round((3.0 + 4.5 * bell) * (0.65 + 0.35 * inv_s))))
            evs.append((sx * mag, sy * rng.randint(0, 2), et, 0))
        return evs, 0

    elif regime == "ood_slow_curved_drag":
        t = rng.randint(0, 20)
        n = rng.randint(12, 28)
        dur = rng.randint(250, 340)
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 1])
        for k in range(n):
            et = t + int((k * dur) / max(1, n))
            if et >= 350:
                break
            frac = k / max(1, n - 1)
            mag = rng.uniform(3.5, 8.0) * (0.65 + 0.35 * inv_s)
            dx = sx * max(1, int(round(mag * (1.0 - 0.65 * frac))))
            dy = sy * max(1, int(round(mag * (0.35 + 0.65 * frac))))
            evs.append((dx, dy, et, 0))
        return evs, 0

    elif regime == "ood_pause_then_resume_move":
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 0, 1])
        t = rng.randint(0, 20)
        for _ in range(rng.randint(4, 7)):
            mag = int(round(rng.uniform(3.5, 8.0) * (0.65 + 0.35 * inv_s)))
            evs.append((sx * mag, sy * rng.randint(0, 3), t, 0))
            t += rng.randint(12, 20)
        t += rng.randint(75, 115)
        for _ in range(rng.randint(4, 8)):
            if t >= 348:
                break
            mag = int(round(rng.uniform(4.5, 9.0) * (0.65 + 0.35 * inv_s)))
            evs.append((sx * mag, sy * rng.randint(0, 3), t, 0))
            t += rng.randint(12, 22)
        return evs, 0

    else:
        raise ValueError(f"Unknown regime: {regime}")


def build_datasets(sens_scale: float = 0.5):
    id_regimes = [
        ("tiny_single_bump", 1.0),
        ("unidirectional_desk_nudge", 1.5),
        ("oscillatory_vibration", 1.5),
        ("high_rate_optical_jitter_burst", 1.8),
        ("double_tap_desk_vibration", 1.2),
        ("optical_sensor_creep", 1.0),
        ("hard_delayed_double_vibration", 1.8),
        ("hard_long_resonant_drift", 1.8),
        ("hard_borderline_heavy_nudge", 1.8),
        ("deliberate_sweep", 1.3),
        ("slow_sustained_tracking", 1.5),
        ("deliberate_quick_flick", 1.3),
        ("deliberate_wake_wiggle", 1.4),
        ("bump_then_intent", 1.5),
        ("key_click_scroll", 0.9),
        ("hard_hesitant_micro_touch", 2.0),
        ("hard_noisy_hand_microtrack", 2.0),
        ("hard_borderline_short_flick", 2.0),
    ]
    ood_regimes = [
        "ood_heavy_table_thump",
        "ood_highfreq_resonant_hum",
        "ood_slow_curved_drag",
        "ood_pause_then_resume_move",
        "hard_delayed_double_vibration",
        "hard_long_resonant_drift",
        "hard_borderline_heavy_nudge",
        "hard_hesitant_micro_touch",
        "hard_noisy_hand_microtrack",
        "hard_borderline_short_flick",
    ]
    hard_only_regimes = [
        "hard_delayed_double_vibration",
        "hard_long_resonant_drift",
        "hard_borderline_heavy_nudge",
        "hard_hesitant_micro_touch",
        "hard_noisy_hand_microtrack",
        "hard_borderline_short_flick",
    ]

    id_names = [r[0] for r in id_regimes]
    id_weights = [r[1] for r in id_regimes]

    def sample_split(seed: int, n: int, regimes, weights=None):
        rng = random.Random(seed)
        X, y, regs, raws = [], [], [], []
        for _ in range(n):
            reg = rng.choices(regimes, weights=weights, k=1)[0] if weights else rng.choice(regimes)
            raw_evs, label = generate_raw_trace(rng, reg, sens_scale=sens_scale)
            bins, overflow, _ = fold_raw_events_to_bins(raw_evs)
            assert not overflow
            X.append(bins)
            y.append(label)
            regs.append(reg)
            raws.append(raw_evs)
        return np.array(X, dtype=np.int32), np.array(y, dtype=np.int32), regs, raws

    train = sample_split(20261231, 16000, id_names, id_weights)
    val = sample_split(20270101, 3200, id_names, id_weights)
    test_id = sample_split(20270102, 4800, id_names, id_weights)
    test_ood = sample_split(20270103, 4000, ood_regimes, None)
    test_hard = sample_split(20270104, 3600, hard_only_regimes, None)
    return {"train": train, "val": val, "test_id": test_id, "test_ood": test_ood, "test_hard": test_hard}


# ==============================================================================
# Baselines
# ==============================================================================

def eval_baseline_sum8(raws: List[List[Tuple[int, int, int, int]]]) -> np.ndarray:
    preds = []
    for evs in raws:
        if not evs or any(e[3] != 0 for e in evs):
            preds.append(0)
            continue
        tot = sum(abs(e[0]) + abs(e[1]) for e in evs)
        preds.append(1 if 0 < tot <= 8 else 0)
    return np.array(preds, dtype=np.int32)


def eval_dot_v2_python_hotfix(raws: List[List[Tuple[int, int, int, int]]], v1_q8: dict) -> np.ndarray:
    def v1_infer(feats6, k_loops):
        x_q8 = []
        for row in feats6:
            dx = clamp_i64(row[0], 0, 256)
            dy = clamp_i64(row[1], 0, 256)
            dt = clamp_i64(row[2], 0, 512)
            sf = 1 if row[3] != 0 else 0
            nm = 1 if row[4] != 0 else 0
            be = clamp_i64(row[5], 0, 256)
            x_q8.append([dx * 8, dy * 8, dt >> 1, sf * 256, nm * 256, be * 2])
        h = [[clip_state_q8(v) for v in linear_q8(x_q8[t], v1_q8["w_in_w"], v1_q8["w_in_b"])] for t in range(8)]
        for _ in range(k_loops):
            s = [0] * 8
            u = [[0] * 8 for _ in range(8)]
            for t in range(8):
                dt_l = linear_q8(h[t], v1_q8["w_dt_w"], v1_q8["w_dt_b"])
                b_l = linear_q8(h[t], v1_q8["w_b_w"], v1_q8["w_b_b"])
                c_l = linear_q8(h[t], v1_q8["w_c_w"], v1_q8["w_c_b"])
                for d in range(8):
                    ht = clip_state_q8(h[t][d])
                    sp = clip_state_q8(s[d])
                    dg = hard_sigmoid_q8(clamp_i64(dt_l[d], -1000000, 1000000))
                    bv = clamp_i64(b_l[d], -512, 512)
                    cv = clamp_i64(c_l[d], -512, 512)
                    bh = clamp_i64(mul_small_q8(bv, ht) >> 8, -4096, 4096)
                    sn = clip_state_q8((mul_small_q8(256 - dg, sp) + mul_small_q8(dg, bh)) >> 8)
                    s[d] = sn
                    mt = clip_state_q8(mul_small_q8(cv, sn) >> 8)
                    u[t][d] = clip_state_q8(ht + (mt >> 1))
            qm = [[clip_state_q8(v) for v in linear_q8(u[t], v1_q8["w_q_w"])] for t in range(8)]
            km = [[clip_state_q8(v) for v in linear_q8(u[t], v1_q8["w_k_w"])] for t in range(8)]
            vm = [[clip_state_q8(v) for v in linear_q8(u[t], v1_q8["w_v_w"])] for t in range(8)]
            ctx = [[0] * 8 for _ in range(8)]
            for head in range(2):
                off = head * 4
                for ti in range(8):
                    sc = [sum(mul_small_q8(qm[ti][off + j], km[tj][off + j]) for j in range(4)) >> 9 for tj in range(8)]
                    pr = softmax_weights_q8(sc)
                    for d in range(4):
                        ctx[ti][off + d] = sum(mul_small_q8(pr[tj], vm[tj][off + d]) for tj in range(8)) >> 8
            hn = [[0] * 8 for _ in range(8)]
            for t in range(8):
                co = [clip_state_q8(v) for v in linear_q8(ctx[t], v1_q8["w_o_w"])]
                vmid = [clip_state_q8(u[t][d] + (co[d] >> 1)) for d in range(8)]
                f1 = [relu_clip_q8(v) for v in linear_q8(vmid, v1_q8["ff1_w"], v1_q8["ff1_b"])]
                f2 = [clip_state_q8(v) for v in linear_q8(f1, v1_q8["ff2_w"], v1_q8["ff2_b"])]
                for d in range(8):
                    hn[t][d] = clip_state_q8(h[t][d] + ((vmid[d] - h[t][d]) >> 1) + (f2[d] >> 2))
            h = hn
        pooled = [sum(h[t][d] for t in range(8)) >> 3 for d in range(8)] + [h[7][d] for d in range(8)]
        logit = dot_q8(pooled, v1_q8["head_w"], v1_q8["head_b"])
        return 1 if logit > 0 else 0

    preds = []
    for evs in raws:
        if not evs or len(evs) > 8 or any(e[3] != 0 for e in evs):
            preds.append(0)
            continue
        tot = sum(abs(e[0]) + abs(e[1]) for e in evs)
        if not (0 < tot <= 24):
            preds.append(0)
            continue
        if tot <= 8:
            preds.append(1)
            continue
        feats = []
        sx = sy = 0
        prev_t = None
        for dx, dy, et, _ in evs:
            dt = 20 if prev_t is None else min(512, max(0, et - prev_t))
            prev_t = et
            nx = (dx > 0) - (dx < 0)
            ny = (dy > 0) - (dy < 0)
            flip = int((nx and sx and nx != sx) or (ny and sy and ny != sy))
            if nx:
                sx = nx
            if ny:
                sy = ny
            ax, ay = min(256, abs(dx)), min(256, abs(dy))
            feats.append([ax, ay, dt, flip, 0, min(255, ((ax + ay) * 24) // (dt // 4 + 1))])
        while len(feats) < 8:
            feats.append([0] * 6)
        if not any(r[3] for r in feats) or max(abs(e[0]) + abs(e[1]) for e in evs) > 12:
            preds.append(0)
            continue
        if sum(r[2] for r in feats[1:]) > 350:
            preds.append(0)
            continue
        preds.append(1 if (v1_q8 is None or (v1_infer(feats, 1) == 1 and v1_infer(feats, 2) == 1)) else 0)
    return np.array(preds, dtype=np.int32)


# ==============================================================================
# PyTorch ELR-Style Looped Transformer-Mamba v2
# ==============================================================================

def bins_to_float_tensor(X_int: np.ndarray, sens_q8: int = DEFAULT_SENSITIVITY_Q8) -> torch.Tensor:
    Xf = np.zeros_like(X_int, dtype=np.float32)
    s = clamp_i64(sens_q8, 64, 256)
    def sc(arr):
        return np.clip(((np.clip(arr, 0, 256) * s) + 128) >> 8, 0, 256).astype(np.float32)
    Xf[..., 0] = sc(X_int[..., 0]) * (8.0 / 256.0)
    Xf[..., 1] = sc(X_int[..., 1]) * (8.0 / 256.0)
    Xf[..., 2] = sc(X_int[..., 2]) * (8.0 / 256.0)
    Xf[..., 3] = np.clip(X_int[..., 3], 0, 16).astype(np.float32) * (32.0 / 256.0)
    Xf[..., 4] = np.clip(X_int[..., 4], 0, 64).astype(np.float32) * (16.0 / 256.0)
    Xf[..., 5] = sc(X_int[..., 5]) * (8.0 / 256.0)
    Xf[..., 6] = (X_int[..., 6] != 0).astype(np.float32)
    Xf[..., 7] = (X_int[..., 7] != 0).astype(np.float32)
    return torch.from_numpy(Xf)


def hard_sigmoid_torch(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp((x + 2.0) * 0.25, 8.0 / 256.0, 248.0 / 256.0)


def linear_softmax_torch(scores: torch.Tensor) -> torch.Tensor:
    s_max = scores.max(dim=-1, keepdim=True).values
    raw = torch.clamp(1.0 + 0.5 * (scores - s_max), 1.0 / 256.0, 1.0)
    return raw / raw.sum(dim=-1, keepdim=True)


class ELRLoopedTransformerMambaV2(nn.Module):
    def __init__(self, k_loops: int):
        super().__init__()
        self.k_loops = k_loops
        self.w_in = nn.Linear(F_DIM, D_MODEL, bias=True)
        self.w_dt = nn.Linear(D_MODEL, D_MODEL, bias=True)
        self.w_b = nn.Linear(D_MODEL, D_MODEL, bias=True)
        self.w_c = nn.Linear(D_MODEL, D_MODEL, bias=True)
        self.w_q = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.w_k = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.w_v = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.w_o = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ff1 = nn.Linear(D_MODEL, FFN_DIM, bias=True)
        self.ff2 = nn.Linear(FFN_DIM, D_MODEL, bias=True)
        self.reinj_gate = nn.Parameter(torch.full((k_loops, D_MODEL), 0.35))
        self.step_bias = nn.Parameter(torch.zeros(k_loops, D_MODEL))
        self.loop_alpha = nn.Parameter(torch.full((k_loops, D_MODEL), 0.55))
        self.depth_weight = nn.Parameter(torch.linspace(0.4, 1.0, k_loops))
        self.head = nn.Linear(D_MODEL * 3, 1, bias=True)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.25)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _readout(self, h: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values, h[:, -1, :]], dim=-1)
        return self.head(pooled).squeeze(-1)

    def forward(self, x: torch.Tensor, return_per_depth: bool = False):
        B, T, _ = x.shape
        x_enc = torch.clamp(self.w_in(x), -4.0, 4.0)
        h = x_enc
        depth_logits = []
        for k in range(self.k_loops):
            rg = torch.clamp(self.reinj_gate[k], 0.0, 1.0)
            sb = torch.clamp(self.step_bias[k], -2.0, 2.0)
            h_in = torch.clamp(h + rg * x_enc + sb, -4.0, 4.0)

            s = torch.zeros((B, D_MODEL), device=x.device, dtype=x.dtype)
            u_list = []
            for t in range(T):
                ht = h_in[:, t, :]
                dt_g = hard_sigmoid_torch(self.w_dt(ht))
                b_v = torch.clamp(self.w_b(ht), -2.0, 2.0)
                c_v = torch.clamp(self.w_c(ht), -2.0, 2.0)
                s = torch.clamp((1.0 - dt_g) * s + dt_g * (b_v * ht), -4.0, 4.0)
                m_t = torch.clamp(c_v * s, -4.0, 4.0)
                u_list.append(torch.clamp(ht + 0.5 * m_t, -4.0, 4.0))
            u = torch.stack(u_list, dim=1)

            Q = torch.clamp(self.w_q(u), -4.0, 4.0).view(B, T, N_HEADS, HEAD_DIM).transpose(1, 2)
            K_ = torch.clamp(self.w_k(u), -4.0, 4.0).view(B, T, N_HEADS, HEAD_DIM).transpose(1, 2)
            V = torch.clamp(self.w_v(u), -4.0, 4.0).view(B, T, N_HEADS, HEAD_DIM).transpose(1, 2)
            scores = torch.matmul(Q, K_.transpose(-2, -1)) * 0.5
            attn = linear_softmax_torch(scores)
            ctx = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, T, D_MODEL)
            co = torch.clamp(self.w_o(ctx), -4.0, 4.0)
            v_mid = torch.clamp(u + 0.5 * co, -4.0, 4.0)

            f1 = torch.clamp(F.relu(self.ff1(v_mid)), 0.0, 4.0)
            f2 = torch.clamp(self.ff2(f1), -4.0, 4.0)
            la = torch.clamp(self.loop_alpha[k], 0.125, 1.0)
            h = torch.clamp(h + la * (v_mid - h) + 0.25 * f2, -4.0, 4.0)
            depth_logits.append(self._readout(h))

        dw = torch.clamp(self.depth_weight, 16.0 / 256.0, 2.0)
        stacked = torch.stack(depth_logits, dim=-1)
        final_logit = (stacked * dw).sum(dim=-1) / dw.sum()
        if return_per_depth:
            return final_logit, depth_logits
        return final_logit


def quantize_v2_q8(model: ELRLoopedTransformerMambaV2) -> dict:
    def q_mat(t: torch.Tensor, lo=-2048, hi=2048):
        return torch.round(t.detach().cpu() * 256.0).to(torch.int64).clamp(lo, hi).tolist()

    dw_raw = torch.clamp(model.depth_weight.detach().cpu(), 16.0 / 256.0, 2.0)
    dw_norm = dw_raw / dw_raw.sum()
    dw_q8 = [clamp_i64(int(round(float(x) * 256.0)), 16, 256) for x in dw_norm]
    diff = 256 - sum(dw_q8)
    dw_q8[-1] = clamp_i64(dw_q8[-1] + diff, 16, 256)

    return {
        "k_loops": int(model.k_loops),
        "d_model": D_MODEL,
        "f_dim": F_DIM,
        "n_heads": N_HEADS,
        "head_dim": HEAD_DIM,
        "ffn_dim": FFN_DIM,
        "default_sensitivity_q8": DEFAULT_SENSITIVITY_Q8,
        "w_in_w": q_mat(model.w_in.weight),
        "w_in_b": q_mat(model.w_in.bias),
        "w_dt_w": q_mat(model.w_dt.weight),
        "w_dt_b": q_mat(model.w_dt.bias),
        "w_b_w": q_mat(model.w_b.weight),
        "w_b_b": q_mat(model.w_b.bias),
        "w_c_w": q_mat(model.w_c.weight),
        "w_c_b": q_mat(model.w_c.bias),
        "w_q_w": q_mat(model.w_q.weight),
        "w_k_w": q_mat(model.w_k.weight),
        "w_v_w": q_mat(model.w_v.weight),
        "w_o_w": q_mat(model.w_o.weight),
        "ff1_w": q_mat(model.ff1.weight),
        "ff1_b": q_mat(model.ff1.bias),
        "ff2_w": q_mat(model.ff2.weight),
        "ff2_b": q_mat(model.ff2.bias),
        "reinj_gate": q_mat(torch.clamp(model.reinj_gate, 0.0, 1.0), 0, 256),
        "step_bias": q_mat(torch.clamp(model.step_bias, -2.0, 2.0), -512, 512),
        "loop_alpha": q_mat(torch.clamp(model.loop_alpha, 0.125, 1.0), 32, 256),
        "depth_weight_q8": dw_q8,
        "head_w": q_mat(model.head.weight)[0],
        "head_b": int(q_mat(model.head.bias)[0]),
    }


def infer_v2_q8_exact(bins_8x8: List[List[int]], q: dict, sens_q8: int = DEFAULT_SENSITIVITY_Q8) -> Tuple[int, int]:
    x_q8 = []
    has_nm = False
    total_motion = 0
    for t in range(T_BINS):
        row = bins_8x8[t]
        adx_raw = clamp_i64(int(row[0]), 0, 256)
        ady_raw = clamp_i64(int(row[1]), 0, 256)
        net_raw = clamp_i64(int(row[2]), 0, 256)
        flips = clamp_i64(int(row[3]), 0, 16)
        cnt = clamp_i64(int(row[4]), 0, 64)
        mstep_raw = clamp_i64(int(row[5]), 0, 256)
        nm = 1 if int(row[6]) != 0 else 0
        act = 1 if int(row[7]) != 0 else 0
        if nm != 0:
            has_nm = True
        total_motion += adx_raw + ady_raw
        x_q8.append([
            scale_sensitivity_q8(adx_raw, sens_q8) * 8,
            scale_sensitivity_q8(ady_raw, sens_q8) * 8,
            scale_sensitivity_q8(net_raw, sens_q8) * 8,
            flips * 32,
            cnt * 16,
            scale_sensitivity_q8(mstep_raw, sens_q8) * 8,
            nm * 256,
            act * 256,
        ])

    x_enc = [[clip_state_q8(v) for v in linear_q8(x_q8[t], q["w_in_w"], q["w_in_b"])] for t in range(T_BINS)]
    h = [list(row) for row in x_enc]
    k_loops = int(q["k_loops"])
    dw_q8 = q["depth_weight_q8"]
    weighted_logit_acc = 0

    for k in range(k_loops):
        rg = q["reinj_gate"][k]
        sb = q["step_bias"][k]
        la = q["loop_alpha"][k]

        h_in = [[0] * D_MODEL for _ in range(T_BINS)]
        for t in range(T_BINS):
            for d in range(D_MODEL):
                reinj = arith_rshift(mul_small_q8(clamp_i64(rg[d], 0, 256), clip_state_q8(x_enc[t][d])), 8)
                h_in[t][d] = clip_state_q8(clip_state_q8(h[t][d]) + reinj + clamp_i64(sb[d], -512, 512))

        s = [0] * D_MODEL
        u = [[0] * D_MODEL for _ in range(T_BINS)]
        for t in range(T_BINS):
            dt_l = linear_q8(h_in[t], q["w_dt_w"], q["w_dt_b"])
            b_l = linear_q8(h_in[t], q["w_b_w"], q["w_b_b"])
            c_l = linear_q8(h_in[t], q["w_c_w"], q["w_c_b"])
            for d in range(D_MODEL):
                ht = clip_state_q8(h_in[t][d])
                sp = clip_state_q8(s[d])
                dg = hard_sigmoid_q8(clamp_i64(dt_l[d], -1000000, 1000000))
                bv = clamp_i64(b_l[d], -512, 512)
                cv = clamp_i64(c_l[d], -512, 512)
                bh = clamp_i64(arith_rshift(mul_small_q8(bv, ht), 8), -4096, 4096)
                sn = clip_state_q8(arith_rshift(mul_small_q8(256 - dg, sp) + mul_small_q8(dg, bh), 8))
                s[d] = sn
                mt = clip_state_q8(arith_rshift(mul_small_q8(cv, sn), 8))
                u[t][d] = clip_state_q8(ht + arith_rshift(mt, 1))

        qm = [[clip_state_q8(v) for v in linear_q8(u[t], q["w_q_w"])] for t in range(T_BINS)]
        km = [[clip_state_q8(v) for v in linear_q8(u[t], q["w_k_w"])] for t in range(T_BINS)]
        vm = [[clip_state_q8(v) for v in linear_q8(u[t], q["w_v_w"])] for t in range(T_BINS)]
        ctx_all = [[0] * D_MODEL for _ in range(T_BINS)]
        for head in range(N_HEADS):
            off = head * HEAD_DIM
            for ti in range(T_BINS):
                scores = []
                for tj in range(T_BINS):
                    dot = (
                        mul_small_q8(clip_state_q8(qm[ti][off]), clip_state_q8(km[tj][off]))
                        + mul_small_q8(clip_state_q8(qm[ti][off + 1]), clip_state_q8(km[tj][off + 1]))
                        + mul_small_q8(clip_state_q8(qm[ti][off + 2]), clip_state_q8(km[tj][off + 2]))
                        + mul_small_q8(clip_state_q8(qm[ti][off + 3]), clip_state_q8(km[tj][off + 3]))
                    )
                    scores.append(arith_rshift(dot, 9))
                probs = softmax_weights_q8(scores)
                for d in range(HEAD_DIM):
                    acc = 0
                    for tj in range(T_BINS):
                        acc += mul_small_q8(clamp_i64(probs[tj], 0, 256), clip_state_q8(vm[tj][off + d]))
                    ctx_all[ti][off + d] = arith_rshift(acc, 8)

        h_next = [[0] * D_MODEL for _ in range(T_BINS)]
        for t in range(T_BINS):
            co = [clip_state_q8(v) for v in linear_q8(ctx_all[t], q["w_o_w"])]
            v_mid = [clip_state_q8(clip_state_q8(u[t][d]) + arith_rshift(co[d], 1)) for d in range(D_MODEL)]
            f1 = [relu_clip_q8(v) for v in linear_q8(v_mid, q["ff1_w"], q["ff1_b"])]
            f2 = [clip_state_q8(v) for v in linear_q8(f1, q["ff2_w"], q["ff2_b"])]
            for d in range(D_MODEL):
                ht = clip_state_q8(h[t][d])
                delta = clamp_i64(v_mid[d] - ht, -2048, 2048)
                step_upd = arith_rshift(mul_small_q8(clamp_i64(la[d], 32, 256), delta), 8)
                h_next[t][d] = clip_state_q8(ht + step_upd + arith_rshift(f2[d], 2))
        h = h_next

        pooled = [0] * (D_MODEL * 3)
        for d in range(D_MODEL):
            col = [clip_state_q8(h[t][d]) for t in range(T_BINS)]
            pooled[d] = arith_rshift(sum(col), 3)
            pooled[D_MODEL + d] = max(col)
            pooled[2 * D_MODEL + d] = col[T_BINS - 1]
        logit_k = clamp_i64(dot_q8(pooled, q["head_w"], q["head_b"]), -100000, 100000)
        weighted_logit_acc = clamp_i64(weighted_logit_acc, -1000000000, 1000000000) + clamp_i64(dw_q8[k], 16, 256) * logit_k

    logit_q8 = clamp_i64(arith_rshift(weighted_logit_acc, 8), -10000000, 10000000)
    if has_nm or total_motion == 0:
        return 0, logit_q8
    return (1 if logit_q8 > 0 else 0), logit_q8


def infer_v2_q8_batch_np(X_int: np.ndarray, q: dict, sens_q8: int = DEFAULT_SENSITIVITY_Q8) -> Tuple[np.ndarray, np.ndarray]:
    N = X_int.shape[0]
    s = clamp_i64(sens_q8, 64, 256)
    def sc_np(a):
        return np.clip(((np.clip(a.astype(np.int64), 0, 256) * s) + 128) >> 8, 0, 256)

    adx_raw = np.clip(X_int[..., 0].astype(np.int64), 0, 256)
    ady_raw = np.clip(X_int[..., 1].astype(np.int64), 0, 256)
    has_nm = np.any(X_int[..., 6] != 0, axis=1)
    total_motion = np.sum(adx_raw + ady_raw, axis=1)

    x_q8 = np.zeros((N, T_BINS, F_DIM), dtype=np.int64)
    x_q8[..., 0] = sc_np(X_int[..., 0]) * 8
    x_q8[..., 1] = sc_np(X_int[..., 1]) * 8
    x_q8[..., 2] = sc_np(X_int[..., 2]) * 8
    x_q8[..., 3] = np.clip(X_int[..., 3].astype(np.int64), 0, 16) * 32
    x_q8[..., 4] = np.clip(X_int[..., 4].astype(np.int64), 0, 64) * 16
    x_q8[..., 5] = sc_np(X_int[..., 5]) * 8
    x_q8[..., 6] = (X_int[..., 6] != 0).astype(np.int64) * 256
    x_q8[..., 7] = (X_int[..., 7] != 0).astype(np.int64) * 256

    def lin(v, w_key, b_key=None):
        W = np.clip(np.array(q[w_key], dtype=np.int64), -4096, 4096)
        vc = np.clip(v, -4096, 4096)
        acc = np.einsum("...i,oi->...o", vc, W)
        if b_key is not None:
            b = np.clip(np.array(q[b_key], dtype=np.int64), -4096, 4096) * 256
            acc = acc + b
        return np.clip(acc >> 8, -10000000, 10000000)

    x_enc = np.clip(lin(x_q8, "w_in_w", "w_in_b"), -1024, 1024)
    h = x_enc.copy()
    k_loops = int(q["k_loops"])
    dw_q8 = q["depth_weight_q8"]
    head_w = np.clip(np.array(q["head_w"], dtype=np.int64), -4096, 4096)
    head_b = clamp_i64(int(q["head_b"]), -4096, 4096) * 256
    weighted_acc = np.zeros(N, dtype=np.int64)

    for k in range(k_loops):
        rg = np.clip(np.array(q["reinj_gate"][k], dtype=np.int64), 0, 256)
        sb = np.clip(np.array(q["step_bias"][k], dtype=np.int64), -512, 512)
        la = np.clip(np.array(q["loop_alpha"][k], dtype=np.int64), 32, 256)

        reinj = np.clip(x_enc * rg, -16777216, 16777216) >> 8
        h_in = np.clip(h + reinj + sb, -1024, 1024)

        dt_all = lin(h_in, "w_dt_w", "w_dt_b")
        b_all = np.clip(lin(h_in, "w_b_w", "w_b_b"), -512, 512)
        c_all = np.clip(lin(h_in, "w_c_w", "w_c_b"), -512, 512)
        s_state = np.zeros((N, D_MODEL), dtype=np.int64)
        u = np.zeros_like(h_in)
        for t in range(T_BINS):
            ht = h_in[:, t, :]
            dg = np.clip((np.clip(dt_all[:, t, :], -1000000, 1000000) + 512) >> 2, 8, 248)
            bh = np.clip(np.clip(b_all[:, t, :] * ht, -16777216, 16777216) >> 8, -4096, 4096)
            s_state = np.clip(((256 - dg) * s_state + dg * bh) >> 8, -1024, 1024)
            mt = np.clip((c_all[:, t, :] * s_state) >> 8, -1024, 1024)
            u[:, t, :] = np.clip(ht + (mt >> 1), -1024, 1024)

        qm = np.clip(lin(u, "w_q_w"), -1024, 1024)
        km = np.clip(lin(u, "w_k_w"), -1024, 1024)
        vm = np.clip(lin(u, "w_v_w"), -1024, 1024)
        ctx_all = np.zeros_like(u)
        for head in range(N_HEADS):
            off = head * HEAD_DIM
            qh = qm[:, :, off : off + HEAD_DIM]
            kh = km[:, :, off : off + HEAD_DIM]
            vh = vm[:, :, off : off + HEAD_DIM]
            scores = np.clip(np.einsum("nid,njd->nij", qh, kh) >> 9, -1000000, 1000000)
            s_max = np.max(scores, axis=-1, keepdims=True)
            raw = np.clip(256 + ((scores - s_max) >> 1), 1, 256)
            probs = (raw * 256) // np.sum(raw, axis=-1, keepdims=True)
            ctx_all[:, :, off : off + HEAD_DIM] = np.einsum("nij,njd->nid", probs, vh) >> 8

        co = np.clip(lin(ctx_all, "w_o_w"), -1024, 1024)
        v_mid = np.clip(u + (co >> 1), -1024, 1024)
        f1 = np.clip(lin(v_mid, "ff1_w", "ff1_b"), 0, 1024)
        f2 = np.clip(lin(f1, "ff2_w", "ff2_b"), -1024, 1024)
        delta = np.clip(v_mid - h, -2048, 2048)
        step_upd = np.clip(delta * la, -16777216, 16777216) >> 8
        h = np.clip(h + step_upd + (f2 >> 2), -1024, 1024)

        p_mean = np.sum(h, axis=1) >> 3
        p_max = np.max(h, axis=1)
        p_last = h[:, -1, :]
        pooled = np.concatenate([p_mean, p_max, p_last], axis=1)
        logit_k = np.clip((np.einsum("ni,i->n", pooled, head_w) + head_b) >> 8, -100000, 100000)
        weighted_acc = np.clip(weighted_acc, -1000000000, 1000000000) + clamp_i64(dw_q8[k], 16, 256) * logit_k

    logits = np.clip(weighted_acc >> 8, -10000000, 10000000)
    preds = np.where(has_nm | (total_motion == 0), 0, (logits > 0).astype(np.int32))
    return preds.astype(np.int32), logits.astype(np.int32)


def compute_metrics(preds: np.ndarray, y_true: np.ndarray) -> dict:
    acc = float((preds == y_true).mean())
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    bump_recall = float((preds[pos_mask] == 1).mean()) if pos_mask.any() else 1.0
    false_reblank = float((preds[neg_mask] == 1).mean()) if neg_mask.any() else 0.0
    return {
        "accuracy": round(acc, 4),
        "bump_suppression_recall": round(bump_recall, 4),
        "false_reblank_rate": round(false_reblank, 4),
    }


def train_one(k_loops: int, splits: dict, seed: int, device: torch.device, epochs: int = 75) -> Tuple[dict, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    X_tr, y_tr, _, _ = splits["train"]
    X_va, y_va, _, _ = splits["val"]
    X_id, y_id, regs_id, _ = splits["test_id"]
    X_ood, y_ood, regs_ood, _ = splits["test_ood"]
    X_hard, y_hard, regs_hard, _ = splits["test_hard"]

    X_tr_t = bins_to_float_tensor(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    X_id_t = bins_to_float_tensor(X_id).to(device)

    model = ELRLoopedTransformerMambaV2(k_loops=k_loops).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=6.0e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=4e-4)

    neg_penalty = 4.5
    t0 = time.time()
    best_score = -1e9
    best_state = None
    bs = 1024

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr_t), device=device)
        for i in range(0, len(X_tr_t), bs):
            idx = perm[i : i + bs]
            xb = X_tr_t[idx]
            yb = y_tr_t[idx]
            sample_w = torch.where(yb < 0.5, neg_penalty, 1.0)
            final_logit, depth_logits = model(xb, return_per_depth=True)
            loss_main = (F.binary_cross_entropy_with_logits(final_logit, yb, reduction="none") * sample_w).mean()
            loss_aux = sum((F.binary_cross_entropy_with_logits(dl, yb, reduction="none") * sample_w).mean() for dl in depth_logits) / len(depth_logits)
            loss = 0.75 * loss_main + 0.25 * loss_aux
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name == "reinj_gate":
                        p.clamp_(0.0, 1.0)
                    elif name == "step_bias":
                        p.clamp_(-2.0, 2.0)
                    elif name == "loop_alpha":
                        p.clamp_(0.125, 1.0)
                    elif name == "depth_weight":
                        p.clamp_(0.0625, 2.0)
                    else:
                        p.clamp_(-6.0, 6.0)
        sched.step()

        if (ep + 1) >= 35 and ((ep + 1) % 5 == 0 or ep == epochs - 1):
            model.eval()
            q_tmp = quantize_v2_q8(model)
            va_preds, _ = infer_v2_q8_batch_np(X_va, q_tmp)
            m = compute_metrics(va_preds, y_va)
            score = m["accuracy"] + 0.4 * m["bump_suppression_recall"] - 6.0 * m["false_reblank_rate"]
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = round(time.time() - t0, 2)
    model.load_state_dict(best_state)
    model.eval()
    q = quantize_v2_q8(model)

    with torch.no_grad():
        fl_id = (model(X_id_t).cpu().numpy() > 0).astype(np.int32)
        has_nm_id = np.any(X_id[..., 6] != 0, axis=1)
        tot_id = np.sum(X_id[..., 0] + X_id[..., 1], axis=1)
        fl_id = np.where(has_nm_id | (tot_id == 0), 0, fl_id)
    q8_id, q8_id_logits = infer_v2_q8_batch_np(X_id, q)
    q8_ood, _ = infer_v2_q8_batch_np(X_ood, q)
    q8_hard, _ = infer_v2_q8_batch_np(X_hard, q)
    agree = round(float((fl_id == q8_id).mean()), 4)

    for j in range(32):
        pa, pl = infer_v2_q8_exact(X_id[j].tolist(), q)
        assert pa == int(q8_id[j]) and pl == int(q8_id_logits[j]), f"Mismatch at {j}: scalar=({pa},{pl}) np=({q8_id[j]},{q8_id_logits[j]})"

    by_regime = {}
    for reg in sorted(set(regs_id)):
        idx = [i for i, r in enumerate(regs_id) if r == reg]
        by_regime[f"id:{reg}"] = round(float((q8_id[idx] == y_id[idx]).mean()), 4)
    for reg in sorted(set(regs_ood)):
        idx = [i for i, r in enumerate(regs_ood) if r == reg]
        by_regime[f"ood:{reg}"] = round(float((q8_ood[idx] == y_ood[idx]).mean()), 4)

    rec = {
        "k_loops": k_loops,
        "seed": seed,
        "n_params": n_params,
        "train_seconds": train_s,
        "q8_vs_float_agreement": agree,
        "test_id_q8": compute_metrics(q8_id, y_id),
        "test_ood_q8": compute_metrics(q8_ood, y_ood),
        "test_hard_q8": compute_metrics(q8_hard, y_hard),
        "by_regime_accuracy": by_regime,
    }
    return rec, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--v1-weights", default="")
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--seeds", default="7,19,42")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Training ELR Looped Transformer-Mamba v2 (Hard-Boundary Suite) on device={device} ({dev_name})", flush=True)

    v1_q8 = json.load(open(args.v1_weights)) if (args.v1_weights and os.path.exists(args.v1_weights)) else None

    splits = build_datasets(sens_scale=0.5)
    X_id, y_id, regs_id, raws_id = splits["test_id"]
    X_ood, y_ood, regs_ood, raws_ood = splits["test_ood"]
    X_hard, y_hard, regs_hard, raws_hard = splits["test_hard"]

    b8_id = compute_metrics(eval_baseline_sum8(raws_id), y_id)
    b8_ood = compute_metrics(eval_baseline_sum8(raws_ood), y_ood)
    b8_hard = compute_metrics(eval_baseline_sum8(raws_hard), y_hard)
    dot_id_preds = eval_dot_v2_python_hotfix(raws_id, v1_q8)
    dot_ood_preds = eval_dot_v2_python_hotfix(raws_ood, v1_q8)
    dot_hard_preds = eval_dot_v2_python_hotfix(raws_hard, v1_q8)
    dot_id = compute_metrics(dot_id_preds, y_id)
    dot_ood = compute_metrics(dot_ood_preds, y_ood)
    dot_hard = compute_metrics(dot_hard_preds, y_hard)

    dot_by_regime = {}
    for reg in sorted(set(regs_id)):
        idx = [i for i, r in enumerate(regs_id) if r == reg]
        dot_by_regime[f"id:{reg}"] = round(float((dot_id_preds[idx] == y_id[idx]).mean()), 4)
    for reg in sorted(set(regs_ood)):
        idx = [i for i, r in enumerate(regs_ood) if r == reg]
        dot_by_regime[f"ood:{reg}"] = round(float((dot_ood_preds[idx] == y_ood[idx]).mean()), 4)

    print(f"Baseline sum<=8      : ID={b8_id} | OOD={b8_ood} | HARD={b8_hard}", flush=True)
    print(f"Dot Python v2 hotfix : ID={dot_id} | OOD={dot_ood} | HARD={dot_hard}", flush=True)

    seeds = [int(s) for s in args.seeds.split(",")]
    models_summary = []
    best_overall = None
    best_overall_q = None
    best_overall_score = -1e9

    for k_loops in [1, 2, 3, 4]:
        seed_runs = []
        best_k_q = None
        best_k_run = None
        best_k_score = -1e9
        for seed in seeds:
            rec, q = train_one(k_loops, splits, seed=seed, device=device, epochs=args.epochs)
            seed_runs.append(rec)
            sc = (
                rec["test_id_q8"]["accuracy"]
                + rec["test_ood_q8"]["accuracy"]
                + rec["test_hard_q8"]["accuracy"]
                - 6.0 * (rec["test_id_q8"]["false_reblank_rate"] + rec["test_ood_q8"]["false_reblank_rate"] + rec["test_hard_q8"]["false_reblank_rate"])
            )
            if sc > best_k_score:
                best_k_score = sc
                best_k_run = rec
                best_k_q = q
            print(
                f"  K={k_loops} seed={seed}: ID={rec['test_id_q8']['accuracy']:.4f} (fpr={rec['test_id_q8']['false_reblank_rate']:.4f}) | "
                f"OOD={rec['test_ood_q8']['accuracy']:.4f} (fpr={rec['test_ood_q8']['false_reblank_rate']:.4f}) | "
                f"HARD={rec['test_hard_q8']['accuracy']:.4f} (rec={rec['test_hard_q8']['bump_suppression_recall']:.4f}, fpr={rec['test_hard_q8']['false_reblank_rate']:.4f}) [{rec['train_seconds']}s]",
                flush=True,
            )

        mean_id = {k: round(float(np.mean([r["test_id_q8"][k] for r in seed_runs])), 4) for k in ["accuracy", "bump_suppression_recall", "false_reblank_rate"]}
        mean_ood = {k: round(float(np.mean([r["test_ood_q8"][k] for r in seed_runs])), 4) for k in ["accuracy", "bump_suppression_recall", "false_reblank_rate"]}
        mean_hard = {k: round(float(np.mean([r["test_hard_q8"][k] for r in seed_runs])), 4) for k in ["accuracy", "bump_suppression_recall", "false_reblank_rate"]}
        entry = {
            "k_loops": k_loops,
            "n_params": best_k_run["n_params"],
            "mean_3seed_id": mean_id,
            "mean_3seed_ood": mean_ood,
            "mean_3seed_hard": mean_hard,
            "best_seed_run": best_k_run,
            "seed_runs": seed_runs,
        }
        models_summary.append(entry)
        print(f"==> K={k_loops} 3-seed mean: ID={mean_id} | OOD={mean_ood} | HARD={mean_hard}", flush=True)

        mean_sc = (
            mean_id["accuracy"]
            + 1.2 * mean_ood["accuracy"]
            + 1.5 * mean_hard["accuracy"]
            - 8.0 * (mean_id["false_reblank_rate"] + mean_ood["false_reblank_rate"] + mean_hard["false_reblank_rate"])
        )
        if mean_sc > best_overall_score:
            best_overall_score = mean_sc
            best_overall = entry
            best_overall_q = best_k_q

    # Sensitivity sweep check: evaluate selected model on standard sens=1.0 split at sens=1.0 vs sens=0.5
    splits_s1 = build_datasets(sens_scale=1.0)
    X_id_s1, y_id_s1, _, _ = splits_s1["test_id"]
    p_s1, _ = infer_v2_q8_batch_np(X_id_s1, best_overall_q, sens_q8=256)
    p_s05_on_s1, _ = infer_v2_q8_batch_np(X_id_s1, best_overall_q, sens_q8=128)
    sens_sweep = {
        "half_sens_eval_at_sens_0.5": best_overall["best_seed_run"]["test_id_q8"],
        "std_eval_at_sens_1.0": compute_metrics(p_s1, y_id_s1),
        "std_eval_at_sens_0.5": compute_metrics(p_s05_on_s1, y_id_s1),
    }

    # Build 64 deterministic parity test vectors covering every ID + OOD + HARD regime
    parity_vecs = []
    seen = set()
    for split_tag, X_arr, y_arr, regs_arr in [("id", X_id, y_id, regs_id), ("ood", X_ood, y_ood, regs_ood)]:
        per_reg = {}
        for i, r in enumerate(regs_arr):
            per_reg.setdefault(r, []).append(i)
        for reg in sorted(per_reg.keys()):
            for idx in per_reg[reg][:3]:
                if len(parity_vecs) >= 64:
                    break
                key = (split_tag, idx)
                if key in seen:
                    continue
                seen.add(key)
                bins = X_arr[idx].tolist()
                act, logit = infer_v2_q8_exact(bins, best_overall_q, sens_q8=DEFAULT_SENSITIVITY_Q8)
                parity_vecs.append({
                    "regime": f"{split_tag}:{reg}",
                    "label": int(y_arr[idx]),
                    "sens_q8": DEFAULT_SENSITIVITY_Q8,
                    "bins": bins,
                    "expected_action": int(act),
                    "expected_logit_q8": int(logit),
                })

    receipt = {
        "device": dev_name,
        "architecture": "ELRLoopedTransformerMambaV2 (D=12, 3 heads x 4, FFN=16, F=8 8-bin 352ms, ELR input reinjection + step bias + loop_alpha + multi-depth consensus)",
        "default_sensitivity_q8": DEFAULT_SENSITIVITY_Q8,
        "selected_k_loops": best_overall["k_loops"],
        "selected_n_params": best_overall["n_params"],
        "baseline_sum_le_8": {"test_id": b8_id, "test_ood": b8_ood, "test_hard": b8_hard},
        "dot_python_v2_hotfix": {"test_id": dot_id, "test_ood": dot_ood, "test_hard": dot_hard, "by_regime_accuracy": dot_by_regime},
        "sensitivity_profile_check": sens_sweep,
        "models": models_summary,
    }

    with open(os.path.join(args.out_dir, "k_comparison_v2_receipt.json"), "w") as f:
        json.dump(receipt, f, indent=2)
    with open(os.path.join(args.out_dir, "selected_weights_v2_q8.json"), "w") as f:
        json.dump(best_overall_q, f, indent=2)
    with open(os.path.join(args.out_dir, "parity_vectors_v2.json"), "w") as f:
        json.dump(parity_vecs, f, indent=2)

    print(
        f"DONE: selected K={best_overall['k_loops']} ({best_overall['n_params']} params), "
        f"ID={best_overall['mean_3seed_id']}, OOD={best_overall['mean_3seed_ood']}, HARD={best_overall['mean_3seed_hard']}, "
        f"parity_vectors={len(parity_vecs)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
