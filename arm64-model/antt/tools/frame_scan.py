#!/usr/bin/env python3
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0
"""Reads a whole ARM64 image (a Mach-O for macOS or a Linux ELF) and lists each function whose frame does not have the shape that `framed`
(Frame.antt) is about.

    python3 -I tools/frame_scan.py IMAGE [--words N]

A function with a frame is found by any `stp x29, x30, [sp...]`. Its shape is the one of `framed` when that word is
`stp x29, x30, [sp, #-16]!` and what follows is `mov x29, sp`, `sub sp` for a size of at least 64 and below 2^24 in steps of 16, written as
`subWords` writes it, then the saves of `preserve` (none, or the first one to four of them), and when each
`mov sp, x29; ldp x29, x30, [sp], #16; ret` up to the next frame has exactly the restores of those saves in front of it. Also listed: each
`ret` that stands after a frame's start and has no pop of x29 and x30 right in front of it: a way out of that function, or else code
without a frame that stands between two functions.

NOT CHECKED: what the words between do. `Body` (the body leaves the frame record, the save slots and the other callee-saved registers
alone) is not looked at, and neither are functions without such an `stp`, jumps out of a function, or the stack check. An image has no symbols
here, so a "function" runs from one such `stp` to the next."""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_program import load  # noqa: E402

RET = 0xD65F03C0
PUSH, SET_FP = 0xA9BF7BFD, 0x910003FD
# `stp x29, x30, [sp...]` with a signed offset, a pre-index or a post-index, whatever the offset.
PAIRS, PAIR_MASK = (0xA9007BFD, 0xA9807BFD, 0xA8807BFD), 0xFFC07FFF
LEAVE = (0x910003BF, 0xA8C17BFD, RET)
SAVES = (0xA93ED3B3, 0xA93DDBB5, 0xA93CE3B7, 0xF81C03B9)
RESTORES = (0xA97ED3B3, 0xA97DDBB5, 0xA97CE3B7, 0xF85C03B9)
HIGH, LOW, FIELD = 0xD14003FF, 0xD10003FF, 0xFFC003FF


def shape(words, i):
    """The prologue at word i: (size, number of saves, what is wrong with it or None)."""
    if words[i] != PUSH or words[i + 1] != SET_FP:
        return None, None, "a frame that starts in another way than `stp x29, x30, [sp, #-16]!; mov x29, sp`"
    j, high, low = i + 2, None, None
    if words[j] & FIELD == HIGH:
        high, j = (words[j] >> 10) & 0xFFF, j + 1
    if words[j] & FIELD == LOW:
        low, j = (words[j] >> 10) & 0xFFF, j + 1
    saves = 0
    while saves < 4 and words[j + saves] == SAVES[saves]:
        saves += 1
    if high is None and low is None:
        return None, saves, "no `sub sp, sp, #size` after the prologue"
    size = (high or 0) * 4096 + (low or 0)
    if size < 64:
        return size, saves, f"a frame of {size} bytes, below 64"
    if size % 16:
        return size, saves, f"a frame of {size} bytes, not a multiple of 16"
    if (high is not None and low == 0) or (high == 0):
        return size, saves, "a `sub` that subtracts nothing"
    return size, saves, None


def restores_before(words, e):
    saves = 4
    while saves and tuple(words[e - saves:e]) != RESTORES[:saves]:
        saves -= 1
    return saves


def scan(words):
    """The frames, the faults by frame, the epilogue count, and the `ret`s with no pop in front, by the frame before them."""
    starts = [i for i in range(len(words) - 8) if words[i] & PAIR_MASK in PAIRS]
    faults, loose, epilogues = {}, {}, 0
    for n, i in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(words)
        _, saves, wrong = shape(words, i)
        if wrong:
            faults.setdefault(i, []).append(wrong)
        for e in range(i + 2, end):
            if words[e] != RET:
                continue
            if tuple(words[e - 2:e + 1]) == LEAVE:
                epilogues += 1
                got = restores_before(words, e - 2)
                if saves is not None and got != saves:
                    faults.setdefault(i, []).append(f"{got} restores before a `ret`, {saves} saves after the prologue")
            # the pop of x29 and x30 in front of the `ret`: any `ldp x29, x30, [sp...]`
            elif (words[e - 1] & PAIR_MASK) & ~0x00400000 not in PAIRS:
                loose.setdefault(i, []).append(e)
    return starts, faults, epilogues, loose


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    show = int(sys.argv[sys.argv.index("--words") + 1]) if "--words" in sys.argv else 0
    data, _, segments = load(args[0])
    total = 0
    for flags, off, vaddr, size in segments:
        if not flags & 1:
            continue
        words = struct.unpack_from("<%dI" % (size // 4), data, off)
        starts, faults, epilogues, loose = scan(words)
        total += len(starts)
        print(f"code at {vaddr:#x}, {size} bytes: {len(starts)} frames, {epilogues} epilogues, "
              f"{len(faults)} not of the shape, {sum(map(len, loose.values()))} other `ret` after a frame start")
        for i, why in sorted(faults.items()):
            print(f"  {vaddr + 4 * i:#x}: {'; '.join(why)}")
            if show:
                print("    " + " ".join(f"{w:08x}" for w in words[i:i + show]))
        for i, at in sorted(loose.items()):
            print(f"  {vaddr + 4 * i:#x}: `ret` without a pop of x29 and x30 in front of it at "
                  + ", ".join(f"{vaddr + 4 * e:#x}" for e in at[:8]) + (f" and {len(at) - 8} more" if len(at) > 8 else ""))
    if not total:
        sys.exit("no frame found: not an image of this backend")


if __name__ == "__main__":
    main()
