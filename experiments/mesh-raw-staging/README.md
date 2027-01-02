# Aligned raw packet staging experiment

This small Rattle program proves scalar admission and bounds for canonical INT4 and FP32 tensor spans in a raw packet, under the stated arithmetic specifications. An admitted INT4 span has an aligned offset, a bounded element count divisible by eight, and exactly n/2 bytes. An FP32 span has a four-byte-aligned offset and exactly 4*n bytes. Both ends stay within the supplied body length. Noncanonical modes fall back to the original decoder; this is not a replacement for the receiver's authentication, admission, shape, round, compression, or lifetime checks.

`cargo-rattle prove --no-cache` succeeded on Preview4 (5 steps); the proved example exits 42. Changing INT4 offset alignment to four bytes or FP32 size to two bytes was independently refused at the corresponding return clause. No claims about physical GPU address validity, concurrency, or full receiver correctness are made.

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 qualify_raw_wire.py` runs the synthetic host benchmark. It compares copied and zero-copy NumPy views on a 163-tensor, 76,138,544-byte fixture, checks every byte, 19 negative cases and 500 permuted manifests. The proposed H2D layout can use one upload instead of 86, preserving every wire byte; a physical CUDA implementation and end-to-end validation are not included. The benchmark measures host decoding/copy overhead only. A new persistent staging slab would consume memory, and must be budgeted before integration. Original codec and merge kernels must stay unchanged.

No production data, live settings, secrets, or GPU work are included.
