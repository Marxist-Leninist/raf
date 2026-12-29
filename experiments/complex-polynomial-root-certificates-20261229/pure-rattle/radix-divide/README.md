# Exact arbitrary-length division by a 64-bit word

For all supported machine slice lengths and nonzero u64 divisors, the native Rattle function divides a little-endian radix-2^64 integer in place and returns the remainder: quotient * divisor + remainder = original value; remainder < divisor; length and per-limb bounds preserved. The invariant is verified, including the zero-length input, without unrolling to a fixed test length.

Actual Preview 4 x86-64 Linux whole-package proof: 5 steps, 31.3 s compiler, 41.881 s wall, peak process-group RSS 905276 KiB. Whole executable returns 42. Both actual unit tests pass (empty and two-word). Replacing propagated remainder with zero invalidates the proof's generated obligation structure; separately, the false exact contract with +1 is rejected at the arithmetic proof, so no successful proof exists for either unchanged negative harness. The released proof kit, checker and OS/hardware are trusted, and executable was built without O3 under a 4 GiB virtual address cap.

Adapted from the released Rattle core (Apache-2.0, copyright retained); returning a remainder with its exact numerical contract is the extension. This does not establish general multiword division, arbitrary rational arithmetic, or the complete polynomial solver. See separate multiplication proof and dynamic runtime experiment.
