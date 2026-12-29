# RAF host dispatch publication regression

`check_publication.py` compiles the actual `raf-mmvq.cu` against a small CUDA-driver fixture. The fixture pauses module loading while a second thread requests a captured launch. A valid dispatcher must decline without invoking an unpublished function. It then checks prepared normal and captured launches, existing unsupported-layout rejection, and 8,000 calls from eight host threads. The CUDA module must load only once.

Run with Python 3, G++ and no GPU:

```sh
python3 tests/check_publication.py . --out /tmp/raf-publication-check
```

The fixture is a host synchronization regression. It does not simulate GPU arithmetic, establish device performance, validate CUDA context destruction/reuse, or constitute an AnTT proof. Actual PTX and model-output qualification remains separate.

## Observed red/green result

At parent commit `867158ca50ab3c6a3e9998b3c0ef7442dc2aab01`, the delayed-load case attempted one launch with a null function before loading completed. With the publication fix it attempted zero, then passed 8,002 normal/captured mocked launches. The unsupported type, strided rows and batched-output cases still declined.

## Scope ruling

The CUDA-driver adapter stays together: it owns driver loading, per-context kernel handles and launch eligibility. Revisit the boundary if another GPU platform or lifecycle authority is added. Kernel source, PTX bytes and numeric order remain unchanged. Performance is unmeasured; this change makes initialization publication defined under C++ concurrency and does not claim a throughput gain.
