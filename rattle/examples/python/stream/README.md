# Stream a frame into a Rattle kernel

This example connects the [Python extension](../README.md) to a blocking
stream socket. Both peers have already agreed on frame length, element format,
shape and native byte order. No header or type conversion is added.

A worker can allocate a slot once, fill it from a stream, scale its contents
with the extension and return the result. For example, given a connected
socket named `peer` and an agreed 4,096-byte float32 frame, run the following
from this directory after installing the wheel.

```python
from array import array
from stream_buffers import recv_scaled_f32_into, send_exact

slot = array("f", [0.0]) * 1024
recv_scaled_f32_into(peer, slot, 4096, factor=0.5)
send_exact(peer, slot, 4096)
```

`recv_exact_into` and `send_exact` also handle byte and 16-bit integer
storage. A native unsigned-short array can carry opaque BF16 bits unchanged.
Only `recv_scaled_f32_into` invokes the kernel, which requires aligned native
float32 data. All three functions validate the local buffer length in bytes
before I/O. They never allocate a new payload from a peer-supplied length.

Keep exclusive use of each slot until the call returns. The Python socket may
release the GIL during I/O. A failed read can leave a partially written slot.
Discard that frame and close the stream on error. Use a timeout appropriate
for the peer and transport. There is no authentication or data integrity
check at this layer.

## Run the tests

From the checkout root in a fresh virtual environment, use the existing
wheel builder. Its default builds the example kernel with rustc. To test a
Rattle-built library, pass the builder's `--library` option as described in
the [parent example](../README.md).

```sh
python rattle/examples/python/build_wheel.py --out-dir dist
python -m pip install --no-deps --no-index dist/rattle_py-*.whl
python rattle/examples/python/stream/test_stream_buffers.py -v
```

The tests use local socket pairs, including partial reads, early EOF, two
consecutive frames, in-place float32 processing, and a 2 MiB payload with a
small send buffer. These checks exercise the binding and the stream adapter.
No formal proof or multi-host throughput result is claimed.

## Optional PyTorch CPU check

With NumPy and PyTorch installed, run
`python rattle/examples/python/stream/check_torch_cpu.py`.
The example receives data into fresh contiguous CPU tensors through NumPy
views and checks the storage addresses. It runs the native scaling kernel
on a 4 MiB float32 tensor. A separate 2 MiB transfer carries every possible
BF16 bit pattern, including NaN payloads, through a uint16 view. The program
compares those buffers as integers.

Use separate, exclusively owned receive buffers outside autograd. A write
through NumPy bypasses PyTorch's version counter. Never use this path to
overwrite a value saved for backward. A caller must handle device transfers
and synchronization explicitly. The Python allocation measurement excludes native
buffers and operating system storage.
