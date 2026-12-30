# CUDA lifecycle trace validation (offline, conditional)

This independent Python experiment models a deliberately restricted CUDA private-context protocol. It calls no CUDA APIs and is not an implementation or verification of the driver. The model assumes complete authentic events, unique logical generation IDs, accurate driver return codes and actual submitted read/write footprints. It does not authenticate traces or enforce a live guard.

Supported: create, push, pop, destroy; owning-context allocation/free; explicit stream creation, submission with bounded numeric ranges, synchronization and destruction. An error returns "driver_error_state_unknown" rather than certifying success or rollback. Resource generations must not be reused, even when numeric addresses are reused. This is a conservative protocol requiring explicit cleanup and synchronization before resource destruction, not the full CUDA API. The one-GiB context cap and bounded trace length are experimental limits, not real driver limits.

Excluded: borrowed/primary contexts, default streams, graphs, managed memory, async allocation, interoperability, peer copies, arbitrary concurrency and authenticated live interception. Same-context numeric span non-overlap does not establish actual addresses, mapping or access permissions. Even a complete empty trace establishes no physical work.

References: [CUDA driver context](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-driver-api/cuda_driver_api/group__CUDA__CTX.html), [memory](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html) and [streams](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-driver-api/cuda_driver_api/group__CUDA__STREAM.html). The documented CUDA 13.5 API is a reference only, not an exact source/binary mapping to the detected Jetson CUDA 13.2.

Run `python3 -B -m unittest -v test_cuda_trace`. Eight test groups passed twice on CPU, including 2,000 independent range-membership cases and nine injected asynchronous error-code cases. No real GPU execution or formal theorem of the Python code.

Jetson R39.2.2 documentation identifies nvgpu as the compute driver for Orin and maps kernel_nvgpu_src to the NVIDIA Tegra nvgpu repository. The desktop open GPU kernel module is not an equivalent implementation. Exact release tag retrieval and source-to-installed-binary refinement remain unestablished. Proprietary CUDA userspace, GPU firmware, CPU/GPU silicon and actual hardware behavior require separate evidence.
