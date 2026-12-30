# Pure-Rattle Complex Polynomial Root Solver and Certificate Verifier

A standalone pure-Rattle (`#![dialect(Rattle)]`) exact root isolator and
certificate verifier for nonzero univariate polynomials over the Gaussian
rationals Q(i), with no dependencies outside `std`.

## What is proved and what rests on tests

The Linux proof checks the stated contracts for the 41 public kernels,
the arbitrary-precision arithmetic and polynomial methods, and six
postconditions on each of `verify` and `isolate`. The latter include
root-box bounds, disjoint interiors, monic factors and the segment
guarantees below. The no-common-root checks for factor pairs and for
a factor and its derivative quantify over **Gaussian rationals**.
Excluding shared zeros over all of ℂ requires a stronger result.

### What subdivision preserves

If `check_segment_enclosure(p, a, b)` accepts, the signed sum of the
ray crossings from `p(a)` to `p(b)` stays the same after inserting any
finite list of Gaussian-rational samples in the closed input box spanned
by `a` and `b`. For an axis-aligned edge this box is the segment itself.
The guarantee also holds for every segment of a successful `verify_contour`
and for the attributed factor contours in successful `verify` and
`isolate` results.

All sample values lie in one rectangle that excludes zero. If a chord
straddles the real axis, that rectangle must lie wholly to the left or
right of zero. On the left there is no positive-ray crossing. On the right
the signed crossing is the change in the indicator of a strictly positive
imaginary part. The intermediate terms cancel, even at a vertex on the
ray. `specs/Refinement.antt` compares sums by cross-addition so a downward
crossing survives natural-number arithmetic. The proof in
`proofs/Refinement.antt` uses the same determinant and sign convention
as `segment_ray_code`. The corollary `refinement_preserves_unit` in
`proofs/Lib.antt` covers arbitrary preceding and following crossing codes.

The contract retains the common image rectangle. In
`proofs/Chords.antt`, `chord_blend_nonzero` uses this witness to show that
every straight-line interpolation between points on two such chords
avoids zero, even for real interpolation parameters.

### From rational samples to the full polynomial curve

For an accepted segment from `a` to `b`, the entire curve
`p(a + t(b - a))` lies in that same zero-excluding rectangle for every
real `t` in [0,1]. The straight-line deformation from this curve to the
chord joining `p(a)` and `p(b)` also avoids zero at every stage.

`proofs/Clamp.antt` approximates a Dedekind real by rationals clipped
to [0,1], including at the endpoints. In `proofs/Curve.antt`,
`horner_limit` passes these approximations through the polynomial one
coefficient at a time. The four **closed** coordinate bounds pass to the
limit, so `curve_inside` can use the verifier's actual enclosure witness.
Pointwise nonvanishing at rational inputs alone would leave a gap here.
`vertex_eval` identifies the exact rational evaluations with the complex
values at the endpoints. Convexity gives `curve_and_chord_nonzero` from
the same `stable` postcondition used for subdivision.

The result concerns the winding test. Grid order, work limits and
enclosure checks still apply to a replacement certificate. The remaining
obligations include connecting the returned winding to the full traversal,
proving the analytic argument principle for the polynomial image, proving
the factor products in `verify`, and establishing solver completeness.
The full JSON codec also has behaviour covered only by tests. The
standalone theorems that assume `CertValid` do not establish that a
successful call to `verify` supplies all its hypotheses.

`cargo-rattle prove` checks the entire program on `x86_64-linux` for memory
safety, overflow freedom, slice bounds, and every `requires`/`ensures` contract
written in `src/*.rt` and `specs/*.antt` (with zero `unsafe`, zero axioms, and
zero `--unproved` functions).

- **Linux proof vs. Windows build/test**: `cargo-rattle prove` produces a
  machine-code proof verdict on `x86_64-linux` only. The crate declares
  `#![targets("x86_64-linux", "x86_64-windows")]` and builds and passes its
  native test and CLI smoke suites on Windows `x86_64`, but Windows binaries
  are built and tested rather than proved to machine code (per Rattle preview
  scope).
- **Shared code between solver and verifier**: `verify` in `src/solver.rt`
  never calls `isolate`, `contour`, or `squarefree_factors`, so it checks a
  certificate from its polynomial and contour partitions without re-running the
  search. However, `verify` and `isolate` share `src/bigint.rt`, `src/poly.rt`,
  and `src/proved_core.rt`; while those shared modules carry functional
  `ensures` contracts checked by `cargo-rattle prove`, the verifier is not an
  independently written implementation.
- **Strict JSON input**: the JSON reader in `src/json.rt` implements RFC 8259
  `\uXXXX` and UTF-16 surrogate-pair decoding, rejects leading-zero JSON numbers
  (such as `007`, `01`, `-01`, `01.5`), rejects duplicate object keys at all
  nesting depths via the proved `bytes_eq_slice` kernel, and rejects unknown
  keys on both the `solve` and `verify` schemas.
- **Performance and work budgets**: `max_work` bounds the number of exact
  contour subdivision steps, not wall-clock time or arbitrary-precision
  bit-length growth. High-degree polynomials such as `x^20 - 1` can take over a
  minute on a busy machine, especially in an unoptimized `prove` build versus
  `cargo-rattle build --release`.

## Layout

- `src/proved_core.rt`: 16 `#[total] pub fn` kernels for radix-2^64 limb
  arithmetic (`add_carry`, `sub_borrow`, `mul_add`, `div_limb`, `shr1_limb`),
  sign and determinant algebra (`sign_neg`, `product_sign`, `diff_sign_ordered`,
  `det_sign_from_cross`), winding counts (`ray_crossing_code`, `net_winding`,
  `winding_counts_slice`), and certificate guards (`box_excludes_zero_signs`,
  `all_segments_exclude_zero`, `rect_disjoint_flags`, `cert_degree_step`).
- `src/json.rt`, `specs/Json.antt`, `proofs/Json.antt`: strict RFC 8259 JSON
  codec with 13 `#[total] pub fn` proved lexical, hex/UTF-16 surrogate,
  escape, strict integer/rational, whitespace, and byte-slice equality kernels
  wired into the live parser and serializer.
- `src/bigint.rt`, `specs/Arith.antt`, `proofs/{Arith,NatCore,NatOps,NatBits,RatArith,IntRatGauss}.antt`:
  arbitrary-precision `Nat`, `Int`, `Rat`, `Gaussian`, and `exact_det_sign`
  over Q(i) with exact functional contracts and canonical/positive-denominator
  invariants.
- `src/poly.rt`, `proofs/{PolyArith,PolyProofs}.antt`: univariate polynomials
  over Q(i)[x], Euclidean GCD, Yun/Musser square-free decomposition,
  arbitrary-precision Cauchy L1 power-of-two root bound (exponential plus
  binary search with no fixed `2^8191` cap), exact complex interval Horner and
  shifted Taylor-Horner enclosures, and segment ray-crossing codes, with full
  functional and enclosure-soundness contracts across all 26 methods and 3
  structs.
- `src/solver.rt`, `specs/Solver.antt`, `proofs/{Solver,MathBridge,ArithBridge}.antt`:
  11 `#[total] pub fn` solver/verifier gate kernels, adaptive contour
  subdivision (`isolate`), certificate verification (`verify`), 6-clause
  semantic contracts on `verify` and `isolate`, and standalone zero-axiom AnTT
  bridges over `ℚ` and Dedekind `ℝ` (`ℂ = ℝ × ℝ`).
- `src/main.rt`: proved `ray_cli_exit_code` kernel plus thin `#[unconfined]`
  CLI (`solve`, `verify`, `ray`, `self-test`) checking stdout write errors,
  and unit/regression tests (`cargo-rattle test`).
- `specs/Lib.antt`, `proofs/Lib.antt`, `proofs/Invariants.antt`: top-level
  specifications, standalone theorems, and loop invariants with termination
  measures.
- `BUILD.bazel`, `run.sh`, `platform_smoke.py`: Bazel targets and native CLI
  behavioral smoke script (Linux/Windows/macOS).

## Proof scope

### 1. Enforced directly on `.rt` code by `cargo-rattle prove`

- All **41 `#[total] pub fn` kernels** across `src/proved_core.rt` (16),
  `src/json.rt` (13), `src/solver.rt` (11), and `src/main.rt` (1) carry exact
  functional `ensures` contracts checked by `cargo-rattle strength --deny-loose`
  (41 fixed, 0 loose, 0 open).
- `src/bigint.rt` enforces exact functional `ensures` contracts across all 73
  `Nat`, `Int`, `Rat`, `Gaussian`, and `exact_det_sign` methods (including
  multi-limb carry propagation and denominator-accurate 2x2 determinant signs)
  plus `Nat::canonical`, `Int::canonical_zero`, and `Rat::denom_pos` ghost
  invariants.
- `src/poly.rt` enforces exact algebraic and soundness contracts across all 26
  methods and 3 structs: `Poly::{trim, zero, one, is_zero, is_one, degree,
  coeff, leading, monic, mul, pow_u64, deriv, div_rem, div_exact, gcd,
  squarefree_factors, strict_bound_check, root_bound, eval_at, shift_coeffs}`,
  `Interval` (`ghost ordered`, `point`, `from_endpoints`, `add`, `sub`, `mul`
  containment soundness), `ComplexBox::excludes_zero_flag`, `interval_horner`
  containment soundness, `enclosure` direct+shifted-Taylor intersection
  soundness, and `segment_ray_code` exactness.
- `src/solver.rt` enforces `Budget` (`ghost bounded: work <= max_work`),
  `Budget::tick`, `contour` (`max_work` preservation), `RectBox::{width,height}`,
  `rbox_corner`, `rect_disjoint`, `edge_point`, `check_segment_enclosure`
  (nonvanishing and subdivision invariance), `polys_coprime` (no shared Gaussian
  rational root), `verify_side_grid`, `verify_contour` (non-degenerate box, 4
  sides, strictly increasing `[0,1]` grids, and certified segments on all 4
  sides), `verify_all_root_boxes_valid`, `verify_all_roots_disjoint`,
  `verify_factors_header_distinct`, `verify_factors_and_build_products` (monic,
  no common Gaussian-rational roots with derivatives or other factors),
  `verify_root_contours_and_factors`,
  and 6-clause postconditions on both `verify` and `isolate` (schema/bits/bound/
  work metadata, root-box bounds/precision, pairwise open-interior disjointness,
  distinct positive factor multiplicities, the factor properties above,
  and four-sided certified factor contours with matching attribution).
- Only `read_input_bytes`, `write_all_fd`, and `main` in `src/main.rt` are
  marked `#[unconfined]` for file/stdio system calls.

### 2. Standalone AnTT mathematical theorems (not invoked by `.rt` contracts)

The following zero-axiom AnTT theorems are checked by `cargo-rattle prove` as
part of `proofs/`, over the same `specs/` definitions, but are standalone
mathematical proofs rather than preconditions/postconditions called directly by
`.rt` code:

- `proofs/Lib.antt`: sign-negation involution, segment-reversal crossing
  antisymmetry (`ray_code_antisymmetry`), and reversed-edge cancellation
  (`flip_count_*`, `reversed_edge_cancels_*`).
- `proofs/Json.antt`: RFC 8259 hex-nibble injectivity, UTF-16 surrogate range
  and injectivity, and strict leading-zero rejection lemmas.
- `proofs/ArithBridge.antt`, `proofs/MathBridge.antt`, and `proofs/Solver.antt`:
  complex ring laws, Brahmagupta-Fibonacci norm multiplicativity, exact
  synthetic Taylor shift, interval Horner and shifted-Taylor intersection
  enclosure soundness, zero-free straight-line chord homotopy in `ℂ \ {0}`,
  2x2 determinant <-> positive-ray crossing iff over `ℚ` and Dedekind `ℝ`, the
  Strict Cauchy L1 Complex Root Bound Theorem over Dedekind `ℂ = ℝ × ℝ`, and
  the `ℚ → ℝ` bridges for `spec_rect_disjoint_q`, `spec_root_box_valid_q`,
  `spec_grid_step_q`, `spec_edge_point_q`, `spec_rbox_corner_q`, and
  `CertValid`. (Two helper lemmas in `proofs/ArithBridge.antt`,
  `box_zero_free_of_excl` and `poly_is_one_eval_ne_zero`, are invoked directly
  by `default_tactic` when proving `src/solver.rt`.)

Whole-program verdict coverage and its trusted base are as documented in
`rattle/docs/WHAT-IS-PROVED.md` and `rattle/docs/THREAT_MODEL.md`.

## Build, prove, and test

```sh
cargo-rattle prove --offline --no-cache
cargo-rattle strength --offline --deny-loose
cargo-rattle test --offline
./target/prove/bin/poly_roots self-test
python3 -B platform_smoke.py --target linux-x86_64 ./target/prove/bin/poly_roots
python3 -B contour_refinement.py ./target/prove/bin/poly_roots
echo '{"coefficients":[1,0,0,0,1],"bits":12}' | ./target/prove/bin/poly_roots solve - > cert.json
./target/prove/bin/poly_roots verify cert.json
```

Run the commands above in a standalone copy of this package with the
Preview 4 kit. In a checkout containing `MODULE.bazel`, `cargo-rattle test`
uses Bazel. The new CLI regression refines both sets of contours for
`(z−1)²(z²+1)`, checks the ray intersections independently with exact
fractions and exercises malformed grids.

Unit tests (`cargo-rattle test --offline`) include explicit regression coverage
for multi-limb coefficients above `2^64`, denominator-sensitive `exact_det_sign`
cases across four distinct prime denominators, forged duplicate-box and
oversized-box certificates, degenerate boxes in `verify_contour`, oversized
factor degrees rejected before GCD, large-coefficient root bounds
(`P(x) = x - 2^8191`), and strict RFC 8259 JSON escapes, leading-zero
rejection, duplicate-key rejection, and unknown-key rejection.
