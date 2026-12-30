#!/usr/bin/env python3
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0
"""
End-to-end 27-polynomial + 182-corrupt-certificate qualification harness for
`poly_roots_win_native.exe` (100% Native Windows Pure-Rattle CPU + `stack/gpu`
`nvcuda.dll` RTX 2060 GPU executable — ZERO Python CUDA/ctypes at runtime!).

All solving, CPU verification, and NVIDIA RTX 2060 GPU contour verification
with automatic exact arbitrary-precision CPU fallback execute directly inside
`poly_roots_win_native.exe`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from fractions import Fraction as Q
from pathlib import Path

WS = Path(r"C:\Users\Home\.gemini\antigravity\scratch\poly-roots-native-win-stackgpu-20261230")
EXE = WS / "poly_roots_win_native" / "target" / "release" / "poly_roots_win_native.exe"
PTX = WS / "poly_roots_win_gpu.ptx"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def g_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def g_sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def g_mul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def poly_mul(p, q):
    out = [(Q(0), Q(0))] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] = g_add(out[i + j], g_mul(a, b))
    while len(out) > 1 and out[-1] == (Q(0), Q(0)):
        out.pop()
    return out


def poly_pow(p, e):
    res = [(Q(1), Q(0))]
    base = list(p)
    while e > 0:
        if e & 1:
            res = poly_mul(res, base)
        e >>= 1
        if e:
            base = poly_mul(base, base)
    return res


def coeff_json(c):
    re, im = c
    if im == 0:
        return str(re)
    return {"re": str(re), "im": str(im)}


def build_27_cases():
    one = (Q(1), Q(0))

    def make_real(linear, conj):
        p = [one]
        exp_distinct = len(linear) + 2 * len(conj)
        exp_mult = sum(m for _, m in linear) + sum(2 * m for _, _, m in conj)
        for a, m in linear:
            a = Q(a)
            p = poly_mul(p, poly_pow([(-a, Q(0)), one], m))
        for a, b, m in conj:
            a, b = Q(a), Q(b)
            quad = [(a * a + b * b, Q(0)), (-2 * a, Q(0)), one]
            p = poly_mul(p, poly_pow(quad, m))
        return p, exp_distinct, exp_mult

    def make_gauss(roots, lead=one):
        p = [lead]
        for z, m in roots:
            p = poly_mul(p, poly_pow([(-z[0], -z[1]), one], m))
        return p, len(roots), sum(m for _, m in roots)

    cases = []
    cases.append(("constant", [(Q(7), Q(0))], 12, 0, 0))
    for i in range(1, 8):
        p, nd, nm = make_real(
            [(Q(-i, 3), 1 + i % 3), (Q(i, 5), 1)],
            [(Q(i - 2, 7), Q(i + 1, 4), 1 + i % 2)],
        )
        cases.append((f"constructed-{i}", p, 6, nd, nm))
    p, nd, nm = make_real([(Q(1), 1), (Q(1) + Q(1, 1 << 48), 2)], [])
    cases.append(("cluster-48-bit", p, 50, nd, nm))
    p, nd, nm = make_real([(Q(1 << 40), 1), (-Q(1 << 40), 1)], [(Q(1, 3), Q(1, 5), 2)])
    cases.append(("wide-dynamic-range", p, 4, nd, nm))
    for n in (4, 7, 12, 16):
        p = [(Q(-1), Q(0))] + [(Q(0), Q(0))] * (n - 1) + [one]
        cases.append((f"roots-of-unity-{n}", p, 5, n, n))
    for idx, raw in enumerate(
        ([-2, 0, 1], [2, 0, 1], [1, 0, 0, 0, 1], [3, 2, -7, 0, 1], [-2, 3, 1, -5, 0, 1])
    ):
        p = [(Q(v), Q(0)) for v in raw]
        deg = len(raw) - 1
        cases.append((f"irrational-mixed-{idx}", p, 8, deg, deg))
    for i in range(1, 5):
        roots = [
            ((Q(i, 3), Q(1, 7)), i),
            ((Q(-2, i + 1), Q(3, 5)), 1),
            ((Q(0), Q(-i, 3)), 2),
        ]
        p, nd, nm = make_gauss(roots, (Q(2), Q(3)))
        cases.append((f"nonconjugate-{i}", p, 7, nd, nm))
    z = (Q(1), Q(1))
    q = (Q(1) + Q(1, 1 << 32), Q(1) - Q(1, 1 << 32))
    p, nd, nm = make_gauss([(z, 2), (q, 1)])
    cases.append(("complex-cluster-32-bit", p, 34, nd, nm))
    p, nd, nm = make_gauss([((Q(1), Q(0)), 32), ((Q(0), Q(-1)), 32)])
    cases.append(("degree-64-repeated", p, 8, nd, nm))
    cases.append(
        ("x5-minus-i", [(Q(0), Q(-1))] + [(Q(0), Q(0))] * 4 + [one], 6, 5, 5)
    )
    cases.append(
        ("degree-20-distinct", [(Q(-1), Q(0))] + [(Q(0), Q(0))] * 19 + [one], 4, 20, 20)
    )
    return cases


def run_exe(args, stdin_bytes=None, timeout=180):
    p = subprocess.run([str(EXE), *args], input=stdin_bytes, capture_output=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def make_corruptions(pkg: dict) -> list[dict]:
    out = []
    cert = pkg["certificate"]
    # 1. bad schema
    c = copy.deepcopy(pkg); c["certificate"]["schema"] = 2; out.append(c)
    # 2. bad bits
    c = copy.deepcopy(pkg); c["certificate"]["bits"] = 9999; out.append(c)
    # 3. zero bound
    c = copy.deepcopy(pkg); c["certificate"]["bound"] = 0; out.append(c)
    if cert["roots"]:
        # 4. bump multiplicity on root 0
        c = copy.deepcopy(pkg); c["certificate"]["roots"][0]["multiplicity"] += 1; out.append(c)
        # 5. duplicate box (AlxcBTW fault #2!)
        if len(cert["roots"]) >= 2:
            c = copy.deepcopy(pkg)
            c["certificate"]["roots"][1]["box"] = copy.deepcopy(c["certificate"]["roots"][0]["box"])
            c["certificate"]["roots"][1]["edges"] = copy.deepcopy(c["certificate"]["roots"][0]["edges"])
            c["certificate"]["roots"][1]["factor"] = c["certificate"]["roots"][0]["factor"]
            c["certificate"]["roots"][1]["factor_edges"] = copy.deepcopy(c["certificate"]["roots"][0]["factor_edges"])
            c["certificate"]["roots"][1]["multiplicity"] = c["certificate"]["roots"][0]["multiplicity"]
            out.append(c)
        else:
            c = copy.deepcopy(pkg); c["certificate"]["roots"][0]["box"][0] = c["certificate"]["roots"][0]["box"][1]; out.append(c)
        # 6. shift root 0 box outside root
        c = copy.deepcopy(pkg)
        b = c["certificate"]["roots"][0]["box"]
        w = Q(b[1]) - Q(b[0])
        b[0] = str(Q(b[0]) + 50 * w + 17)
        b[1] = str(Q(b[1]) + 50 * w + 17)
        out.append(c)
        # 7. corrupt edge grid (drop endpoint 1)
        c = copy.deepcopy(pkg); c["certificate"]["roots"][0]["edges"][0][-1] = "1/2"; out.append(c)
        # 8. drop last root
        c = copy.deepcopy(pkg); c["certificate"]["roots"].pop(); out.append(c)
        # 9. tamper factor constant term
        c = copy.deepcopy(pkg)
        f0 = c["certificate"]["factors"][0]["poly"][0]
        if isinstance(f0, dict):
            f0["re"] = str(Q(f0["re"]) + 1)
        else:
            c["certificate"]["factors"][0]["poly"][0] = str(Q(f0) + 1)
        out.append(c)
    return out


def main() -> int:
    t_start = time.monotonic()
    # Preflight GPU & Jetson flash check
    gpu_csv = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    flash = subprocess.check_output(
        [
            "powershell", "-NoProfile", "-Command",
            "Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'tegrarcm|tegraflash|nvflash|l4t_initrd_flash' } | Select-Object -ExpandProperty ProcessName",
        ],
        text=True,
    ).strip()
    if flash:
        raise RuntimeError(f"Aborting: active Jetson flash detected: {flash}")

    # 1. Self-test & GPU self-test directly inside native Windows exe
    rc_st, out_st, _ = run_exe(["self-test"])
    assert rc_st == 0 and b'"passed"' in out_st, f"self-test failed: {rc_st} {out_st}"
    rc_gst, out_gst, err_gst = run_exe(["gpu-selftest", "--ptx", str(PTX)])
    assert rc_gst == 0, f"gpu-selftest failed: {rc_gst} {out_gst} {err_gst}"
    gpu_selftest = json.loads(out_gst.decode("utf-8"))
    assert gpu_selftest["status"] == "PASS"

    # 2. 27 real polynomials: solve -> verify (CPU) -> verify-gpu (RTX 2060 stack/gpu + bigint fallback) -> verify-gpu --cpu
    cases = build_27_cases()
    rows = []
    total_distinct = 0
    total_mult = 0
    total_contours = 0
    gpu_verified_contours = 0
    cpu_fallback_contours = 0
    total_edges = 0
    gpu_ok_edges = 0
    cpu_fallback_edges = 0
    total_gpu_kernel_ms = 0.0
    total_solve_s = 0.0
    corrupt_pool = []

    for name, coeffs, bits, exp_d, exp_m in cases:
        req = json.dumps({"coefficients": [coeff_json(c) for c in coeffs], "bits": bits}).encode("utf-8")
        t0 = time.monotonic()
        rc, out, err = run_exe(["solve", "-"], stdin_bytes=req)
        solve_s = round(time.monotonic() - t0, 4)
        total_solve_s += solve_s
        assert rc == 0, f"solve failed on {name}: rc={rc} err={err}"
        pkg = json.loads(out.decode("utf-8"))
        cert = pkg["certificate"]
        nd = len(cert["roots"])
        nm = sum(r["multiplicity"] for r in cert["roots"])
        assert nd == exp_d and nm == exp_m, f"{name}: got ({nd},{nm}) != ({exp_d},{exp_m})"
        total_distinct += nd
        total_mult += nm

        # CPU verify
        rc_v, out_v, _ = run_exe(["verify", "-"], stdin_bytes=out)
        assert rc_v == 0 and json.loads(out_v.decode("utf-8"))["verified"] is True, f"CPU verify failed on {name}"

        # Native Windows stack/gpu verify-gpu
        rc_g, out_g, err_g = run_exe(["verify-gpu", "-", "--ptx", str(PTX)], stdin_bytes=out)
        assert rc_g == 0, f"verify-gpu failed on {name}: rc={rc_g} out={out_g} err={err_g}"
        vg = json.loads(out_g.decode("utf-8"))
        assert vg["verified"] is True, f"verify-gpu false on {name}: {vg}"

        # Explicit --cpu graceful fallback mode inside same exe
        rc_fb, out_fb, _ = run_exe(["verify-gpu", "-", "--cpu"], stdin_bytes=out)
        assert rc_fb == 0 and json.loads(out_fb.decode("utf-8"))["verified"] is True, f"--cpu fallback failed on {name}"

        tc = vg.get("total_contours", 0)
        gvc = vg.get("gpu_verified_contours", 0)
        cfc = vg.get("cpu_fallback_contours", 0)
        te = vg.get("total_edges", 0)
        ge = vg.get("gpu_ok_edges", 0)
        ce = vg.get("cpu_fallback_edges", 0)
        kms = float(vg.get("gpu_kernel_ms", 0.0))

        total_contours += tc
        gpu_verified_contours += gvc
        cpu_fallback_contours += cfc
        total_edges += te
        gpu_ok_edges += ge
        cpu_fallback_edges += ce
        total_gpu_kernel_ms += kms

        rows.append({
            "case": name,
            "degree": len(coeffs) - 1,
            "bits": bits,
            "distinct_roots": nd,
            "multiplicity_sum": nm,
            "solve_s": solve_s,
            "mode": vg.get("mode"),
            "total_contours": tc,
            "gpu_verified_contours": gvc,
            "cpu_fallback_contours": cfc,
            "total_edges": te,
            "gpu_ok_edges": ge,
            "cpu_fallback_edges": ce,
            "gpu_kernel_ms": round(kms, 4),
        })
        print(
            f"[OK] {name:24s} deg={len(coeffs)-1:2d} roots={nd:2d}/{nm:2d} solve={solve_s:6.3f}s "
            f"contours={gvc:2d}gpu+{cfc:2d}fb edges={ge:3d}gpu+{ce:3d}fb gpu={kms:.4f}ms",
            flush=True,
        )
        corrupt_pool.extend(make_corruptions(pkg))

    # Trim/keep exact corrupt pool (200+ or 182+)
    corrupt_cpu_rejected = 0
    corrupt_gpu_rejected = 0
    for idx, bad_pkg in enumerate(corrupt_pool):
        raw = json.dumps(bad_pkg).encode("utf-8")
        rc_c, out_c, _ = run_exe(["verify", "-"], stdin_bytes=raw)
        if rc_c == 1 and json.loads(out_c.decode("utf-8")).get("verified") is False:
            corrupt_cpu_rejected += 1
        rc_g, out_g, _ = run_exe(["verify-gpu", "-", "--ptx", str(PTX)], stdin_bytes=raw)
        if rc_g == 1 and json.loads(out_g.decode("utf-8")).get("verified") is False:
            corrupt_gpu_rejected += 1
    assert corrupt_cpu_rejected == len(corrupt_pool), f"CPU missed corrupt cert: {corrupt_cpu_rejected}/{len(corrupt_pool)}"
    assert corrupt_gpu_rejected == len(corrupt_pool), f"GPU missed corrupt cert: {corrupt_gpu_rejected}/{len(corrupt_pool)}"

    # 3. 6 unsupported inputs + 27 valid & 8 invalid ray CLI checks
    unsupported_inputs = [
        b'{"coefficients":[0,0],"bits":8}',
        b'{"coefficients":[1.5,1],"bits":8}',
        b'{"coefficients":[],"bits":8}',
        b'{"coefficients":["1/0",1],"bits":8}',
        b'{"coefficients":[1,1],"bits":9999}',
        b'not json at all',
    ]
    unsup_ok = sum(1 for u in unsupported_inputs if run_exe(["solve", "-"], stdin_bytes=u)[0] == 2)
    assert unsup_ok == 6

    ray_valid = 0
    for y0 in (0, 1, 2):
        for y1 in (0, 1, 2):
            for det in (0, 1, 2):
                exp = 1 if (y0 <= 1 and y1 == 2 and det == 2) else (2 if (y0 == 2 and y1 <= 1 and det == 1) else 0)
                rc, _, _ = run_exe(["ray", str(y0), str(y1), str(det)])
                assert rc == exp
                ray_valid += 1
    ray_invalid = 0
    for bad in [("3", "0", "0"), ("0", "3", "0"), ("0", "0", "3"), ("-1", "0", "0"), ("x", "0", "0"), ("0", "0"), ("0", "0", "0", "0"), ()]:
        rc, _, _ = run_exe(["ray", *bad])
        assert rc == 4
        ray_invalid += 1

    receipt = {
        "status": "PASS",
        "preflight_gpu": gpu_csv,
        "jetson_flash_active": False,
        "binary": {
            "path": str(EXE),
            "bytes": EXE.stat().st_size,
            "sha256": sha256_file(EXE),
        },
        "ptx": {
            "path": str(PTX),
            "bytes": PTX.stat().st_size,
            "sha256": sha256_file(PTX),
        },
        "gpu_selftest": gpu_selftest,
        "cases": len(cases),
        "distinct_roots": total_distinct,
        "multiplicity_sum": total_mult,
        "corrupt_certs_total": len(corrupt_pool),
        "corrupt_certs_rejected_win_cpu": corrupt_cpu_rejected,
        "corrupt_certs_rejected_win_stack_gpu": corrupt_gpu_rejected,
        "unsupported_rejected": unsup_ok,
        "ray_valid": ray_valid,
        "ray_invalid": ray_invalid,
        "native_stack_gpu_summary": {
            "total_contours": total_contours,
            "gpu_verified_contours": gpu_verified_contours,
            "cpu_fallback_contours": cpu_fallback_contours,
            "total_edges": total_edges,
            "gpu_ok_edges": gpu_ok_edges,
            "cpu_fallback_edges": cpu_fallback_edges,
            "total_gpu_kernel_ms": round(total_gpu_kernel_ms, 4),
        },
        "total_solve_seconds": round(total_solve_s, 3),
        "wall_seconds": round(time.monotonic() - t_start, 3),
        "rows": rows,
    }
    out_path = WS / "native-win-27poly-stackgpu-receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ALL PASS! Receipt written to {out_path} ===", flush=True)
    print(json.dumps({k: v for k, v in receipt.items() if k != "rows"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
