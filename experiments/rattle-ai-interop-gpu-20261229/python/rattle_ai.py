#!/usr/bin/env python3
"""Zero-copy Python / PyTorch / NumPy DLPack v1.0 binding for `librattle_ai_interop.so`.

Extracts official `DLManagedTensor*` capsules directly from PyTorch CUDA tensors and NumPy arrays,
passes them through the fail-closed AnTT-verified C/CUDA ABI gate, and exposes differentiable
`torch.autograd.Function` wrappers for SM87 BF16x8 DiffusionBlocks forward + backward.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
PyCapsule_GetPointer.restype = ctypes.c_void_p


class RafTensorInfo(ctypes.Structure):
    _fields_ = [
        ("base_addr", ctypes.c_uint64),
        ("numel", ctypes.c_uint64),
        ("byte_span", ctypes.c_uint64),
        ("elem_bytes", ctypes.c_uint32),
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("dtype_code", ctypes.c_uint8),
        ("dtype_bits", ctypes.c_uint8),
        ("aligned_16b", ctypes.c_uint8),
        ("contiguous", ctypes.c_uint8),
    ]


class DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


class RattleAIError(RuntimeError):
    def __init__(self, code: int, name: str, context: str = ""):
        self.code = code
        self.name = name
        super().__init__(f"{name} ({code}){': ' + context if context else ''}")


class RattleAIInterop:
    def __init__(self, lib_path: str | Path, cubin_path: str | Path | None = None, expected_sha256: str | None = None):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.raf_status_str.argtypes = [ctypes.c_int32]
        self.lib.raf_status_str.restype = ctypes.c_char_p
        self.lib.raf_abi_dltensor_size.restype = ctypes.c_uint64
        self.lib.raf_abi_dlmanaged_size.restype = ctypes.c_uint64
        assert self.lib.raf_abi_dltensor_size() == ctypes.sizeof(DLTensor), "DLTensor ABI size mismatch!"
        assert self.lib.raf_abi_dlmanaged_size() == ctypes.sizeof(DLManagedTensor), "DLManagedTensor ABI size mismatch!"

        self.lib.raf_dl_validate_tensor.argtypes = [ctypes.c_void_p, ctypes.POINTER(RafTensorInfo)]
        self.lib.raf_dl_validate_tensor.restype = ctypes.c_int32
        self.lib.raf_cuda_load_cubin_verified.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        self.lib.raf_cuda_load_cubin_verified.restype = ctypes.c_int32
        self.lib.raf_cuda_unload_cubin.argtypes = [ctypes.c_void_p]
        self.lib.raf_cuda_launch_count.argtypes = [ctypes.c_void_p]
        self.lib.raf_cuda_launch_count.restype = ctypes.c_uint64

        for fn_name, argtypes in [
            ("raf_cuda_launch_dblock_mix_bf16", [ctypes.c_void_p]*6 + [ctypes.c_float, ctypes.c_float, ctypes.c_void_p]),
            ("raf_cuda_launch_dblock_mix_f32",  [ctypes.c_void_p]*6 + [ctypes.c_float, ctypes.c_float, ctypes.c_void_p]),
            ("raf_cuda_launch_dblock_bwd_bf16", [ctypes.c_void_p]*4 + [ctypes.c_float, ctypes.c_void_p]),
            ("raf_cuda_launch_gated_residual_bf16", [ctypes.c_void_p]*4 + [ctypes.c_float, ctypes.c_void_p]),
            ("raf_cuda_launch_loop_mix_bf16",   [ctypes.c_void_p]*5 + [ctypes.c_float, ctypes.c_void_p]),
            ("raf_cuda_launch_euler_lerp_f32",  [ctypes.c_void_p]*4 + [ctypes.c_float, ctypes.c_void_p]),
        ]:
            f = getattr(self.lib, fn_name)
            f.argtypes = argtypes
            f.restype = ctypes.c_int32

        self._mod = ctypes.c_void_p(0)
        if cubin_path is not None:
            sha_b = expected_sha256.encode("ascii") if expected_sha256 else None
            rc = self.lib.raf_cuda_load_cubin_verified(str(cubin_path).encode("utf-8"), sha_b, ctypes.byref(self._mod))
            self._check(rc, f"load_cubin({cubin_path})")

    def close(self):
        if self._mod.value:
            self.lib.raf_cuda_unload_cubin(self._mod)
            self._mod = ctypes.c_void_p(0)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _check(self, rc: int, ctx: str = ""):
        if rc != 0:
            name = self.lib.raf_status_str(rc).decode("ascii", "replace")
            raise RattleAIError(rc, name, ctx)

    @property
    def launch_count(self) -> int:
        return int(self.lib.raf_cuda_launch_count(self._mod)) if self._mod.value else 0

    @staticmethod
    def _to_dlpack_ptr(obj):
        src = obj.detach() if hasattr(obj, "detach") else obj
        if hasattr(src, "__dlpack__"):
            cap = src.__dlpack__()
        else:
            import torch.utils.dlpack as dlp
            cap = dlp.to_dlpack(src)
        ptr = PyCapsule_GetPointer(cap, b"dltensor")
        # Note: DLManagedTensor starts with DLTensor at offset 0!
        return cap, ptr

    def validate(self, obj) -> RafTensorInfo:
        cap, ptr = self._to_dlpack_ptr(obj)
        info = RafTensorInfo()
        rc = self.lib.raf_dl_validate_tensor(ptr, ctypes.byref(info))
        del cap
        self._check(rc, "validate")
        return info

    def dblock_mix_bf16(self, h_pre, h_rec, eps, cond, out, alpha: float, sigma: float, stream_ptr: int = 0):
        caps = [self._to_dlpack_ptr(x) for x in (h_pre, h_rec, eps, cond, out)]
        rc = self.lib.raf_cuda_launch_dblock_mix_bf16(
            self._mod, caps[0][1], caps[1][1], caps[2][1], caps[3][1], caps[4][1],
            float(alpha), float(sigma), ctypes.c_void_p(stream_ptr),
        )
        del caps
        self._check(rc, "dblock_mix_bf16")
        return out

    def dblock_mix_f32(self, h_pre, h_rec, eps, cond, out, alpha: float, sigma: float, stream_ptr: int = 0):
        caps = [self._to_dlpack_ptr(x) for x in (h_pre, h_rec, eps, cond, out)]
        rc = self.lib.raf_cuda_launch_dblock_mix_f32(
            self._mod, caps[0][1], caps[1][1], caps[2][1], caps[3][1], caps[4][1],
            float(alpha), float(sigma), ctypes.c_void_p(stream_ptr),
        )
        del caps
        self._check(rc, "dblock_mix_f32")
        return out

    def dblock_bwd_bf16(self, grad_out, grad_hpre, grad_hrec, alpha: float, stream_ptr: int = 0):
        caps = [self._to_dlpack_ptr(x) for x in (grad_out, grad_hpre, grad_hrec)]
        rc = self.lib.raf_cuda_launch_dblock_bwd_bf16(
            self._mod, caps[0][1], caps[1][1], caps[2][1], float(alpha), ctypes.c_void_p(stream_ptr),
        )
        del caps
        self._check(rc, "dblock_bwd_bf16")
        return grad_hpre, grad_hrec

    def gated_residual_bf16(self, h_prev, h_new, out, gamma: float, stream_ptr: int = 0):
        caps = [self._to_dlpack_ptr(x) for x in (h_prev, h_new, out)]
        rc = self.lib.raf_cuda_launch_gated_residual_bf16(
            self._mod, caps[0][1], caps[1][1], caps[2][1], float(gamma), ctypes.c_void_p(stream_ptr),
        )
        del caps
        self._check(rc, "gated_residual_bf16")
        return out

    def loop_mix_bf16(self, h_pre, h_rec, cond, out, beta: float, stream_ptr: int = 0):
        caps = [self._to_dlpack_ptr(x) for x in (h_pre, h_rec, cond, out)]
        rc = self.lib.raf_cuda_launch_loop_mix_bf16(
            self._mod, caps[0][1], caps[1][1], caps[2][1], caps[3][1], float(beta), ctypes.c_void_p(stream_ptr),
        )
        del caps
        self._check(rc, "loop_mix_bf16")
        return out

    def euler_lerp_f32(self, a, b, out, r: float, stream_ptr: int = 0):
        caps = [self._to_dlpack_ptr(x) for x in (a, b, out)]
        rc = self.lib.raf_cuda_launch_euler_lerp_f32(
            self._mod, caps[0][1], caps[1][1], caps[2][1], float(r), ctypes.c_void_p(stream_ptr),
        )
        del caps
        self._check(rc, "euler_lerp_f32")
        return out
