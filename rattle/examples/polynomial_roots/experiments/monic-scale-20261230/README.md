# Conditional exact all-point monic-scale bridge

Frozen upstream PR #1216 commit `8858553cf6ec7995d9985cd2a27a6ad37c0c812f`; add-only RAF proof packet. Prior independent native equality proof `a8b2a75ec8a83c3c3b1eb7ba1edffaab008ccbc3` proves successful representation comparison gives exact semantic coefficient equality. Existing frozen `Poly::monic` successful return guarantees canonical result, nonempty original, nonzero leading coefficient and exact `poly_scale_div` representation.

New machine-checked AnTT theorem `accepted_monic_scale` proves for arbitrary lists of exact Gaussian-rational coefficients and all `z : Gauss`:
- Given `product ≡ monic`, `monic ≡ poly_scale_div original lead` and nonzero `lead`,
- `gauss_mul lead (poly_eval product z) ≡ poly_eval original z`.

This composes the exact successful-return scale contract and previous equality bridge **at the mathematical interface**, not as a complete runtime solver proof. Original scale is essential, not simply monic evaluation equals original evaluation. The proof extracts exact ring/division/scale lemmas from frozen `proofs/PolyArith.antt` Git blob c59e5ab5883bbed40fd1765b0b268374932bbfd2 and `proofs/Arith.antt` blob 1e3cda6d0ea7963b05c7ae0bb5c8eb53853fdff0, then supplies the new congruence/composition. No added axioms or finite length/value restrictions. No claim of actual `Poly::monic` runtime rechecking or whole theorem complete.

## Actual qualification

Rattle Preview4 kit 9e57822798fe1ee3dd8db771fc9cd88ac631c053 binary SHA256 92172bca5632c6940f13a93da7af946df35c637191c1d41e501b0d5a80ff3570. Positive RC0 in 24.8996s including kit check,896528KiB sampled group RSS. Theorem SHA bb0f74e525f0d1ad0ffc3ea04fe789bd5a57a7757b29b01cabd06b562a897920; proof63340cedc82afc0384af02c4fb019ef4f4eb4b56d8afee725fc39e71bda2f54d; crate typing6b3c903fc25a9ae66cdffd96af15a26dd315bf34d7f6f01db127ce5e693bdc10; smoke ELF/verdict bdf873c836a4e7311ab5df62c1b9d117604ac5a4fae9afd64f0c4cc5aa36cf36. Native exit42 is only proof-package smoke, not solver or native monic-helper execution.

Wrong-leading-scalar mutant replaces `lead` with `gauss_one` in the theorem's conclusion, unchanged proof. Rejected RC101 at the exact type mismatch,14.4043s,679412KiB. Concrete witness original 4+2z, monic/product 2+z, z=1 gives original6 vs unscaled3. Independent exact BigInt Gaussian-rational oracle: 216 monic polynomials with 24 different complex nonzero leading coefficients and degrees 0–8, four rational-complex argument points each. 864/864 exact original-scale identities; wrong product 864/864 rejected; wrong leading scalar 864/864 rejected; zero lead rejected. Finite oracle is separate from arbitrary-length theorem.

The fuller native modular composition candidate was interrupted by cloud transport reset; verdict unknown. No publication of that unqualified runtime helper. Next stage requires actual native helper check and negative control, then native per-step product/sf accumulator contracts and complete frozen solver integration with outer verify proof. Further whole solver correctness and analytic winding remain open.

## Reproduce

Run from this directory: `cargo-rattle prove --offline -j 1 --no-cache --compiler "$RATTLE_KIT" --target-dir package-proof`, then `package-proof/prove/bin/poly_roots` (exit42). For negative in an isolated copy use `controls/omit-leading-scale.antt` as `proofs/MonicScale.antt`. `node controls/monic-oracle.js` reproduces finite exact checks. Guard: one CPU, 4GiB AS, sampled 990000KiB group RSS, host available8GiB, wall timeout100s.
