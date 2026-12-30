"""Rattle SM87 v4 CUDA Driver: 10 zero-spill SM87 training & inference kernels + autograd helpers."""
import ctypes, hashlib, threading
from pathlib import Path
from typing import Dict, Optional, Tuple
import torch

CUBIN_DEFAULT = Path(__file__).resolve().parent / "rattle_sm87_v4_all.sm87.cubin"
KERNELS = (
    "rattle_sm87_vpad64_to_128_bf16",
    "rattle_sm87_vunpad128_to_64_bf16",
    "rattle_sm87_fused_bias_relu_bf16",
    "rattle_sm87_fused_relu_bwd_bf16",
    "rattle_sm87_w8a16_gemv_bf16",
    "rattle_sm87_w8a16_gemv_relu_bf16",
    "rattle_sm87_w8a16_gemv_add_bf16",
    "rattle_sm87_w8a16_gemv_f32",
    "rattle_sm87_decode_attn_bf16",
    "rattle_sm87_layernorm_bf16",
)


def quantize_linear_w8(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric INT8 quantization: W_f32 ~= scale[:, None] * W_i8."""
    wf = weight.detach().float()
    max_abs = wf.abs().amax(dim=1).clamp_min(1e-8)
    scale = (max_abs / 127.0).contiguous().to(device=weight.device, dtype=torch.float32)
    w_i8 = torch.round(wf / scale[:, None]).clamp(-127, 127).to(dtype=torch.int8, device=weight.device).contiguous()
    return w_i8, scale


class RattleV4Driver:
    def __init__(self, cubin_path: Optional[Path] = None):
        self.cubin_path = Path(cubin_path) if cubin_path else CUBIN_DEFAULT
        self.use_cubin = False
        self.cubin_sha256 = ""
        self.fns: Dict[str, ctypes.c_void_p] = {}
        self.total_launches = 0
        if not (self.cubin_path.exists() and torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 7)):
            return
        raw = self.cubin_path.read_bytes()
        self.cubin_sha256 = hashlib.sha256(raw).hexdigest()
        cuda = ctypes.CDLL("libcuda.so.1")
        cuda.cuInit.argtypes = [ctypes.c_uint]; cuda.cuInit.restype = ctypes.c_int
        cuda.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]; cuda.cuCtxGetCurrent.restype = ctypes.c_int
        cuda.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]; cuda.cuCtxSetCurrent.restype = ctypes.c_int
        cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]; cuda.cuModuleLoadData.restype = ctypes.c_int
        cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]; cuda.cuModuleGetFunction.restype = ctypes.c_int
        cuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        cuda.cuLaunchKernel.restype = ctypes.c_int
        assert cuda.cuInit(0) == 0
        _ = torch.zeros(1, device="cuda")
        self._ctx = ctypes.c_void_p()
        assert cuda.cuCtxGetCurrent(ctypes.byref(self._ctx)) == 0 and self._ctx.value
        self._tls = threading.local()
        self._buf = ctypes.create_string_buffer(raw, len(raw))
        self._mod = ctypes.c_void_p()
        assert cuda.cuModuleLoadData(ctypes.byref(self._mod), ctypes.cast(self._buf, ctypes.c_void_p)) == 0
        for name in KERNELS:
            fn = ctypes.c_void_p()
            assert cuda.cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode("ascii")) == 0, f"missing {name}"
            self.fns[name] = fn
        self.cuda = cuda
        self.use_cubin = True

    def _launch(self, name: str, gx: int, bx: int, args: list, smem_bytes: int = 0) -> None:
        if not getattr(self._tls, 'bound', False):
            self.cuda.cuCtxSetCurrent(self._ctx)
            self._tls.bound = True
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = self.cuda.cuLaunchKernel(self.fns[name], gx, 1, 1, bx, 1, 1, smem_bytes, stream, arr, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed rc={rc}")
        self.total_launches += 1

    def vpad64_to_128(self, v: torch.Tensor) -> torch.Tensor:
        vc = v.contiguous()
        out = torch.empty(vc.shape[:-1] + (128,), device=vc.device, dtype=torch.bfloat16)
        n_rows = vc.numel() // 64
        self._launch("rattle_sm87_vpad64_to_128_bf16", (n_rows * 8 + 255) // 256, 256,
                     [ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(vc.data_ptr()), ctypes.c_uint32(n_rows)])
        return out

    def vunpad128_to_64(self, z: torch.Tensor) -> torch.Tensor:
        zc = z.contiguous()
        out = torch.empty(zc.shape[:-1] + (64,), device=zc.device, dtype=torch.bfloat16)
        n_rows = zc.numel() // 128
        self._launch("rattle_sm87_vunpad128_to_64_bf16", (n_rows * 8 + 255) // 256, 256,
                     [ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(zc.data_ptr()), ctypes.c_uint32(n_rows)])
        return out

    def fused_bias_relu(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        xc, bc = x.contiguous(), bias.contiguous()
        out = torch.empty_like(xc)
        self._launch("rattle_sm87_fused_bias_relu_bf16", (xc.numel() // 8 + 255) // 256, 256,
                     [ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(xc.data_ptr()), ctypes.c_uint64(bc.data_ptr()),
                      ctypes.c_uint32(bc.numel()), ctypes.c_uint32(xc.numel())])
        return out

    def fused_relu_bwd(self, dy: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dyc, yc = dy.contiguous(), y.contiguous()
        dx = torch.empty_like(dyc)
        self._launch("rattle_sm87_fused_relu_bwd_bf16", (dyc.numel() // 8 + 255) // 256, 256,
                     [ctypes.c_uint64(dx.data_ptr()), ctypes.c_uint64(dyc.data_ptr()), ctypes.c_uint64(yc.data_ptr()),
                      ctypes.c_uint32(dyc.numel())])
        return dx

    def w8a16_gemv(self, x: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor, bias: Optional[torch.Tensor] = None,
                   out: Optional[torch.Tensor] = None) -> torch.Tensor:
        m, k = w_i8.shape
        if out is None: out = torch.empty((1, 1, m), device=x.device, dtype=torch.bfloat16)
        self._launch("rattle_sm87_w8a16_gemv_bf16", (m + 3) // 4, 128,
                     [ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(w_i8.data_ptr()),
                      ctypes.c_uint64(scale.data_ptr()), ctypes.c_uint64(bias.data_ptr() if bias is not None else 0),
                      ctypes.c_uint64(x.data_ptr()), ctypes.c_uint32(1 if bias is not None else 0),
                      ctypes.c_uint32(m), ctypes.c_uint32(k)], smem_bytes=k * 4)
        return out

    def w8a16_gemv_relu(self, x: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
                        out: Optional[torch.Tensor] = None) -> torch.Tensor:
        m, k = w_i8.shape
        if out is None: out = torch.empty((1, 1, m), device=x.device, dtype=torch.bfloat16)
        self._launch("rattle_sm87_w8a16_gemv_relu_bf16", (m + 3) // 4, 128,
                     [ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(w_i8.data_ptr()),
                      ctypes.c_uint64(scale.data_ptr()), ctypes.c_uint64(bias.data_ptr()),
                      ctypes.c_uint64(x.data_ptr()), ctypes.c_uint32(m), ctypes.c_uint32(k)], smem_bytes=k * 4)
        return out

    def w8a16_gemv_add(self, x: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor, res: torch.Tensor,
                       bias: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        m, k = w_i8.shape
        if out is None: out = torch.empty((1, 1, m), device=x.device, dtype=torch.bfloat16)
        self._launch("rattle_sm87_w8a16_gemv_add_bf16", (m + 3) // 4, 128,
                     [ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(w_i8.data_ptr()),
                      ctypes.c_uint64(scale.data_ptr()), ctypes.c_uint64(bias.data_ptr() if bias is not None else 0),
                      ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(res.data_ptr()),
                      ctypes.c_uint32(1 if bias is not None else 0), ctypes.c_uint32(m), ctypes.c_uint32(k)], smem_bytes=k * 4)
        return out

    def w8a16_gemv_f32(self, x: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
                       out: Optional[torch.Tensor] = None) -> torch.Tensor:
        m, k = w_i8.shape
        if out is None: out = torch.empty((1, m), device=x.device, dtype=torch.float32)
        self._launch("rattle_sm87_w8a16_gemv_f32", (m + 3) // 4, 128,
                     [ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(w_i8.data_ptr()),
                      ctypes.c_uint64(scale.data_ptr()), ctypes.c_uint64(bias.data_ptr()),
                      ctypes.c_uint64(x.data_ptr()), ctypes.c_uint32(m), ctypes.c_uint32(k)], smem_bytes=k * 4)
        return out

    def decode_attn(self, q: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor, g_pos: torch.Tensor,
                    out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if out is None: out = torch.empty((1, 1, 1024), device=q.device, dtype=torch.bfloat16)
        self._launch("rattle_sm87_decode_attn_bf16", 16, 128,
                     [ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(q.data_ptr()),
                      ctypes.c_uint64(kb.data_ptr()), ctypes.c_uint64(vb.data_ptr()),
                      ctypes.c_uint64(g_pos.data_ptr()), ctypes.c_uint32(kb.shape[2])])
        return out

    def layernorm_1024(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5,
                       out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if out is None: out = torch.empty_like(x)
        self._launch("rattle_sm87_layernorm_bf16", 1, 128,
                     [ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(x.data_ptr()),
                      ctypes.c_uint64(weight.data_ptr()), ctypes.c_uint64(bias.data_ptr()),
                      ctypes.c_float(eps), ctypes.c_uint32(1024)])
        return out


class RattleVPadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, drv):
        ctx.drv = drv
        return drv.vpad64_to_128(v)
    @staticmethod
    def backward(ctx, grad_out):
        return ctx.drv.vunpad128_to_64(grad_out), None


class RattleVUnpadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, drv):
        ctx.drv = drv
        return drv.vunpad128_to_64(z)
    @staticmethod
    def backward(ctx, grad_out):
        return ctx.drv.vpad64_to_128(grad_out), None


class RattleBiasReluFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias, drv):
        y = drv.fused_bias_relu(x, bias)
        ctx.save_for_backward(y)
        ctx.drv = drv
        return y
    @staticmethod
    def backward(ctx, dy):
        (y,) = ctx.saved_tensors
        dx = ctx.drv.fused_relu_bwd(dy, y)
        db = dx.float().sum(dim=tuple(range(dx.ndim - 1))).to(dx.dtype)
        return dx, db, None
