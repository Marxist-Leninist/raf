#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA driver-only discovery; creates no context and allocates no device memory."""
import argparse
import ctypes as C
import json
import sys

def _call(lib, name, types, *args):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = C.c_int
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{name}: CUDA_ERROR {rc}")

def inspect_driver(lib, ordinal=0):
    if type(ordinal) is not int or ordinal < 0 or ordinal > 2147483647:
        raise ValueError("invalid device ordinal")
    pi = C.POINTER(C.c_int)
    _call(lib, "cuInit", [C.c_uint], 0)
    version, count = C.c_int(), C.c_int()
    _call(lib, "cuDriverGetVersion", [pi], C.byref(version))
    _call(lib, "cuDeviceGetCount", [pi], C.byref(count))
    if count.value < 0 or ordinal >= count.value:
        raise ValueError(f"device ordinal {ordinal} unavailable; count={count.value}")
    device, major, minor = C.c_int(), C.c_int(), C.c_int()
    _call(lib, "cuDeviceGet", [pi, C.c_int], C.byref(device), ordinal)
    # Driver API CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR/MINOR.
    for attr, output in ((75, major), (76, minor)):
        _call(lib, "cuDeviceGetAttribute", [pi, C.c_int, C.c_int],
              C.byref(output), attr, device.value)
    name = C.create_string_buffer(256)
    _call(lib, "cuDeviceGetName", [C.POINTER(C.c_char), C.c_int, C.c_int],
          name, len(name), device.value)
    if major.value <= 0 or minor.value < 0 or version.value <= 0:
        raise ValueError("invalid CUDA driver response")
    return {"driver_api_version":version.value, "device_count":count.value,
            "ordinal":ordinal, "name":name.value.decode("utf-8", errors="replace"),
            "compute_capability":[major.value,minor.value],
            "matches_sm87":(major.value,minor.value)==(8,7),
            "device_kernel_test":False, "torch_required":False}

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        filename = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
        loader = C.WinDLL if sys.platform == "win32" else C.CDLL
        report = inspect_driver(loader(filename), args.device)
        print(json.dumps(report, sort_keys=True))
        return 0 if report["matches_sm87"] else 2
    except (OSError, AttributeError, RuntimeError, ValueError) as exc:
        print(json.dumps({"driver_probe_error":str(exc), "device_kernel_test":False},
                         sort_keys=True))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
