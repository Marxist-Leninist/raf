# Metal vector addition

`metal::vector_add(a, b)` takes two equally long slices of `u32`. It returns
an empty vector for two empty slices. Otherwise the Mac compiles
[`add.metal`](src/add.metal) at run time, copies the inputs into shared
buffers, runs the kernel and waits for the command buffer to finish.
The host checks every result against addition modulo 2³² on the CPU.

Each [threadgroup](https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/dispatchthreadgroups%28_%3Athreadsperthreadgroup%3A%29)
has 64 threads. The last group rounds up and the kernel checks the index
before touching a buffer. Each output starts as the complement of the
expected sum, so a missing write fails the comparison too.

## Run on a Mac

From the repository root with Rust and Python 3 on the path, run

```sh
out=$(mktemp -d)
STACK_OUT="$out" stack/test.sh metal && "$out/metal"
python3 -B stack/controls.py metal
```

The example must print `Metal and CPU agree on all 1025 sums`.
The example exits 2 with `Unavailable` on other platforms or when there
is no Metal device. A compiler, pipeline or command error, or a wrong sum,
exits 1. There is no CPU fallback.

## What has been checked

On 2026-12-30 all six tests and the example passed on an Apple M4 Pro with
macOS 26.5.2 (25F84) and rustc 1.100.1. On 2027-01-01 they passed on
[four more Macs](https://github.com/rattle-foundation/rattle/pull/1676#pullrequestreview-6585869712):
an M4 Pro with macOS 15.3.1, an M1 Pro with macOS 26.2 and two of GitHub's,
one with Apple silicon and macOS 26.7.3, the other with an Intel processor,
a virtual GPU and macOS 15.8.3. No Intel Mac with its own GPU has run it.

The portable tests also ran on Linux. They check empty and unequal inputs,
group counts, wraparound, build and runtime errors and a deliberately
wrong answer at each index. With a device the tests also run the kernel
at lengths 1, 63, 64, 65 and 1025 and try to compile invalid Metal source.
Only the device tests can return early for `Unavailable`.

We rely on the Objective-C calling conventions and object lifetimes, the
Metal compiler and driver, and the CPU seeing the GPU's writes to
[shared buffers](https://developer.apple.com/documentation/metal/mtlstoragemode/shared)
after completion. The comparison tests one hand-written kernel. There is
no compiler target or proof here.
