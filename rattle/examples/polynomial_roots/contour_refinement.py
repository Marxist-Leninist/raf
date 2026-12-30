#!/usr/bin/env python3
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise contour subdivision on (z-1)^2 (z^2+1) using the native CLI."""
import argparse
import json
import subprocess
from copy import deepcopy
from fractions import Fraction
from pathlib import Path


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def run(binary, args, expected, obj=None):
    data = None if obj is None else json.dumps(obj, separators=(",", ":")).encode()
    proc = subprocess.run([binary, *args], input=data, capture_output=True, timeout=30)
    require(proc.returncode == expected,
            f"{args}: expected exit {expected}, got {proc.returncode}: {proc.stdout[:200]!r} {proc.stderr[:200]!r}")
    return proc.stdout


def verify(binary, obj, valid):
    result = json.loads(run(binary, ["verify", "-"], 0 if valid else 1, obj))
    require(result == {"verified": valid}, f"unexpected verification response: {result}")


def image(coeffs, x, y):
    re = im = 0
    for c in reversed(coeffs):
        re, im = x * re - y * im + c, x * im + y * re
    return re, im


def crossing(a, b):
    # Intersect the chord with y=0 using exact division, independently of the
    # verifier's determinant test. Include the lower endpoint, exclude the upper.
    x, y = a
    u, v = b
    if (y > 0) == (v > 0):
        return 0
    intercept = x + (u - x) * (-y) / (v - y)
    require(intercept != 0, "chord meets zero")
    return (1 if v > y else -1) if intercept > 0 else 0


def refine(box, edges, coeffs):
    x0, x1, y0, y1 = box
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    winding = 0
    for grid, (x, y), (u, v) in zip(edges, corners, corners[1:]):
        def sample(t):
            return image(coeffs, x + (u - x) * t, y + (v - y) * t)

        # Include the exact axis intersection even when it is not dyadic.
        axis = -y / (v - y) if x == u else -x / (u - x)
        knots = list(map(Fraction, grid))
        new = [knots[0]]
        for a, b in zip(knots, knots[1:]):
            inside = {(a + b) / 2}
            if a < axis < b:
                inside.add(axis)
            inserted = sorted(inside)
            points = [sample(t) for t in [a, *inserted, b]]
            before = crossing(points[0], points[-1])
            after = sum(crossing(p, q) for p, q in zip(points, points[1:]))
            require(before == after, f"crossing changed on [{a}, {b}]")
            winding += after
            new.extend(inserted)
            new.append(b)
        grid[:] = map(str, new)
    require(winding == 1, f"expected unit winding, got {winding}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    binary = parser.parse_args().binary.resolve()
    # Split at (1, 0) in both directions. Each pair must count exactly once.
    # A crossing of the negative ray (last case) contributes nothing.
    for signs, code in [("102", 0), ("022", 1), ("201", 2), ("011", 0), ("121", 0)]:
        require(run(binary, ["ray", *signs], code) == b"", "unexpected ray output")

    request = {"coefficients": [1, -2, 2, -2, 1], "bits": 4}
    obj = json.loads(run(binary, ["solve", "-"], 0, request))
    verify(binary, obj, True)
    roots = obj["certificate"]["roots"]
    expected = {(1, 0): 2, (0, 1): 1, (0, -1): 1}
    for root in roots:
        box = tuple(map(Fraction, root["box"]))
        x0, x1, y0, y1 = box
        hits = [z for z in expected if x0 < z[0] < x1 and y0 < z[1] < y1]
        require(len(hits) == 1, f"wrong root count inside {box}")
        mult = expected.pop(hits[0])
        require(root["multiplicity"] == mult, "wrong multiplicity")
        refine(box, root["edges"], [-1, 1, -1, 1])
        refine(box, root["factor_edges"], [-1, 1] if mult == 2 else [1, 0, 1])
    require(not expected, "missing root")
    verify(binary, obj, True)

    for field in ("edges", "factor_edges"):
        side = roots[0][field][0]
        step = Fraction(side[1]) / 3
        duplicate = ["0", side[1], *side[1:]]
        reversed_pair = ["0", str(2 * step), str(step), *side[1:]]
        for broken in (duplicate, reversed_pair, side[1:], side[:-1]):
            bad = deepcopy(obj)
            bad["certificate"]["roots"][0][field][0] = broken
            verify(binary, bad, False)
    print("Passed 6 contour refinements, 8 broken grids and 5 ray checks")


if __name__ == "__main__":
    main()
