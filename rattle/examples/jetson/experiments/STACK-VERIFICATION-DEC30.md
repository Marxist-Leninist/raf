# Jetson CPU, CUDA and GPU verification experiments

All files are independent experiments, not production code. Existing launch arithmetic, CUDA lifecycle, asynchronous-copy and A64 host-span contracts are separate from the installed driver. The CPU-host Rattle checks are verified x86-64 arithmetic functions, not AArch64 or SM87 generated ISA programs.

| Layer | Actual checked evidence | Remaining boundary |
| --- | --- | --- |
| CUDA lifecycle | 8 offline test groups, twice; 2,000 range cases and 9 injected errors | real driver events, authentic trace, complete API semantics |
| A64 CPU | 3 scalar native proofs, 99,334 distinct test cases, 246,752 byte checks, 2 false-body rejections | actual instruction lowering, MMU/OS mapping, processor hardware |
| SM87 GPU | 5 scalar native proofs, 154,857 oracle conditions, 4 false-body rejections | actual PTX-to-SASS and device memory visibility, silicon |
| Jetson installed stack | read-only device identity and API detection on an Orin R39.2.2 / CUDA 13.2 system | public driver source-to-binary link, proprietary CUDA userspace and firmware, physical hardware |

No live trainer, driver, OS or firmware changes. There is no claim of whole-driver, whole-CPU or whole-GPU verification. See each experiment's README and qualification receipts for exact assumptions and reproduction instructions.
