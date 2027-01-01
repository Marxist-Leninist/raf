# SPDX-License-Identifier: Apache-2.0
"""Check the stream example with PyTorch CPU tensors sharing storage with NumPy."""
import socket
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from stream_buffers import recv_exact_into, recv_scaled_f32_into, send_exact


def run():
    print("CPU PyTorch", torch.__version__, "NumPy", np.__version__)
    if not __debug__:
        raise RuntimeError("Run without -O so the numerical assertions execute")
    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for is_f32 in (True, False):
            left, right = socket.socketpair()
            with left, right:
                left.settimeout(3)
                right.settimeout(3)
                seq = torch.arange(1048576).reshape(2, 512, 1024)
                src = seq.float() / 16 if is_f32 else seq.to(torch.uint16).view(torch.bfloat16)
                target = torch.empty_like(src)
                send = src.numpy() if is_f32 else src.view(torch.uint16).numpy()
                dst = target.numpy() if is_f32 else target.view(torch.uint16).numpy()
                assert send.ctypes.data == src.data_ptr()
                assert dst.ctypes.data == target.data_ptr()
                tracemalloc.start()
                tx = pool.submit(send_exact, left, send, send.nbytes)
                if is_f32:
                    recv_scaled_f32_into(right, dst, send.nbytes, 0.5)
                else:
                    recv_exact_into(right, dst, send.nbytes)
                tx.result()
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                if is_f32:
                    assert torch.equal(src * 0.5, target)
                else:
                    assert torch.equal(src.view(torch.uint16), target.view(torch.uint16))
                print(src.dtype, tuple(src.shape), send.nbytes,
                      "bytes, shared CPU storage verified, exact result, Python tracemalloc peak bytes", peak)


if __name__ == "__main__":
    run()
