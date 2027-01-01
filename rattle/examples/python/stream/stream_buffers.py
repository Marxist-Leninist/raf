# SPDX-License-Identifier: Apache-2.0
"""Receive fixed-size stream payloads directly into reusable CPU buffers."""

from contextlib import contextmanager
import ctypes
import sys

import rattle_py


_NATIVE = "<" if sys.byteorder == "little" else ">"
_FLOAT32 = {"f", "@f", "=f", _NATIVE + "f"}
# Only plain numerical storage can safely be overwritten with incoming bytes.
_FORMATS = _FLOAT32 | {prefix + t for prefix in ("", "@", "=", _NATIVE) for t in "bBHh"}


@contextmanager
def _payload(buffer, nbytes, *, writable, f32=False):
    """Validate local capacity against a previously negotiated payload length."""
    with memoryview(buffer) as view:
        if type(nbytes) is not int or nbytes != view.nbytes:
            raise ValueError("payload length must match the entire buffer in bytes")
        if not view.c_contiguous or (writable and view.readonly):
            raise ValueError("expected contiguous storage, writable when receiving")
        if view.format not in _FORMATS:
            raise TypeError("expected native byte, 16-bit integer or float32 storage")
        if f32:
            if view.format not in _FLOAT32 or view.itemsize != 4:
                raise TypeError("the scale kernel requires native float32")
            if nbytes and ctypes.addressof(ctypes.c_char.from_buffer(view)) % 4:
                raise ValueError("the scale kernel requires 4-byte alignment")
        # CPython cannot cast a multidimensional zero-size view. Empty frames
        # require no socket call, and the native kernel accepts an empty view.
        if not nbytes:
            yield view, None
            return
        with view.cast("B") as raw:
            yield view, raw


def _fill(sock, raw):
    offset = 0
    while offset < len(raw):
        with raw[offset:] as tail:
            count = sock.recv_into(tail)
        if not count:
            raise EOFError(f"received {offset} of {len(raw)} bytes")
        offset += count


def recv_exact_into(sock, dst, nbytes):
    """Read one payload. On any stream error discard the partial result."""
    with _payload(dst, nbytes, writable=True) as (_, raw):
        if raw is not None:
            _fill(sock, raw)


def recv_scaled_f32_into(sock, dst, nbytes, factor):
    """Fill dst, then run the native kernel on that same complete frame."""
    factor = float(factor)
    with _payload(dst, nbytes, writable=True, f32=True) as (view, raw):
        if raw is not None:
            _fill(sock, raw)
        rattle_py.scale_inplace(view, factor)


def send_exact(sock, src, nbytes):
    """Send one contiguous frame without a payload-sized bytes conversion."""
    with _payload(src, nbytes, writable=False) as (_, raw):
        if raw is not None:
            sock.sendall(raw)
