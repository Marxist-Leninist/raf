# Exact factor-product accumulation (experimental proof packet)

Frozen upstream PR #1216 commit `8858553cf6ec7995d9985cd2a27a6ad37c0c812f`; this is an add-only experiment, **not** a change to the PR or a verified whole solver. The original `verify_factors_and_build_products` proves per-factor monicity, squarefreeness over Gaussian-rational arguments, and pairwise coprimality but its successful return contract did not identify the two returned polynomial accumulators. Its native loop multiplies `product` by `factor.pow_u64(m)` and `sf` by `factor`. The inner loop traversing prior factors must preserve both accumulators. The accepted certificate compares `product != p_monic`.

## Checked result

The exact upstream Arith spec is copied with one added recurrence `factor_eval_prefix`. Exact upstream Gaussian-rational identity/associativity proofs are extracted from `proofs/PolyArith.antt`. New AnTT theorems `prefix_shift` and `prefix_right_equivalent` prove, for every natural length and arbitrary index-to-Gauss function, that the runtime-shaped left fold with unit at zero equals an independent right recursive product. Thus the lemma covers both multiplicity-powered factor evaluations and unweighted factor evaluations, when fed those respective functions. No finite range bound, no new axiom. The package proof is not the whole upstream executable. Its native exit 42 is only a package smoke.

Actual Rattle Preview4 kit 9e57822798fe1ee3dd8db771fc9cd88ac631c053 binary SHA256 92172bca5632c6940f13a93da7af946df35c637191c1d41e501b0d5a80ff3570. Proof RC0, 19.7896 s including kit check, 884320 KiB sampled process-group RSS, one CPU 4GiB AS cap, no-cache. Theorem SHA256 d83cf7b11712ef74172c295f2eff92abf545670c702e0c93cd782d61b285618b; crate typing SHA256 6b3c903fc25a9ae66cdffd96af15a26dd315bf34d7f6f01db127ce5e693bdc10; verdict SHA256 bdf873c836a4e7311ab5df62c1b9d117604ac5a4fae9afd64f0c4cc5aa36cf36. False omitted-factor right fold rejected RC101, 11.5639 s, 669924 KiB. Exact output included in receipt.

Independent JavaScript BigInt Gaussian-integer oracle: 2058 coefficient convolution/evaluation checks against both folds; among 1372 nontrivial multi-factor cases omitted/swap/stale mutations rejected 1274/1282/1299; a concrete witness is factors (z+1)^1, (z+2)^2 evaluated at z=1, weighted=18, squarefree=6, omitted=2, stale=4. This is a finite exact integer subset diagnostic, not general rational native solver testing.

## Reproduce

From this directory with existing compatible Rattle kit: `cargo-rattle prove --offline -j 1 --no-cache --compiler "$RATTLE_KIT" --target-dir package-proof`. Run `node controls/oracle.js`. To exercise negative control in a separate copy, replace `proofs/FactorAssembly.antt` with `controls/omitted-factor.antt` and prove under identical options. Expected proof rejection, not a runtime failure.

## Explicit unqualified integration candidate

`UNQUALIFIED-INTEGRATION.patch` is **not applied or checked**. It adds success contracts to the original solver and prefix invariants to both nested loops, plus a named exact monic comparison contract. The patch uses the same recurrence as the independently checked mathematical proof, but the full crate checker has NOT established generated-state field availability, initialization via polynomial-one evaluation, loop update composition through Mul/Pow contracts, or structural equality to semantic scaling at this new helper. Those proof obligations and propagation to the top-level `verify` contract remain open; so does the full rational-to-real/complex root and winding argument. Do not treat this packet as a complete certificate-correctness proof. Existing upstream source is untouched.
