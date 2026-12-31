# Pure-Rattle Complex Polynomial Root Solver and Certificate Verifier

A standalone pure-Rattle (`#![dialect(Rattle)]`) exact root isolator and
certificate verifier for nonzero univariate polynomials over the Gaussian
rationals Q(i), with no dependencies outside `std`.

## What is proved and what rests on tests

The contracts, which `cargo-rattle prove` proves of the program, say:

- the limb, sign, winding-count and certificate-guard kernels, the strict JSON
  kernels and the big-number arithmetic compute what their `ensures` say;
- when `verify` accepts, or `isolate` answers: the schema, precision and bound
  header holds, the root boxes are valid, small enough and pairwise disjoint,
  the factors are monic, the multiplicities are positive and distinct, and each
  factor has no root in common with its derivative or with another factor and
  no zero on the four sides of its boxes, **at every Gaussian rational point**.

They do not say that the roots are right. In particular they do not say that the
winding number around a box is 1, that the factors multiply to the polynomial,
that the root bound holds, or that no root is missing: `verify` checks all four,
and that rests on tests. "No zero" and "coprime" at Gaussian rational points is
weaker than over the complex numbers: for `x^2 - 2` it says nothing about the
two roots. That the winding number counts the roots in a box (the argument
principle) is not proved here either.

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
  search. It is not an independently written implementation: `verify` and
  `isolate` share `src/bigint.rt`, `src/poly.rt` and `src/proved_core.rt`, and a
  fault that those contracts leave open passes both.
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
  over Q(i), with canonical and positive-denominator invariants.
- `src/poly.rt`, `proofs/{PolyArith,PolyProofs}.antt`: univariate polynomials
  over Q(i)[x], Euclidean GCD, Yun/Musser square-free decomposition, a Cauchy L1
  power-of-two root bound (exponential plus binary search with no fixed
  `2^8191` cap), interval Horner and shifted Taylor-Horner enclosures, and
  segment ray-crossing codes.
- `src/solver.rt`, `specs/Solver.antt`, `proofs/ArithBridge.antt`:
  11 `#[total] pub fn` solver/verifier gate kernels, adaptive contour
  subdivision (`isolate`), certificate verification (`verify`), and their
  contracts.
- `src/main.rt`: proved `ray_cli_exit_code` kernel plus thin `#[unconfined]`
  CLI (`solve`, `verify`, `ray`, `self-test`) checking stdout write errors,
  and unit/regression tests (`cargo-rattle test`).
- `specs/Lib.antt`, `proofs/Lib.antt`, `proofs/Invariants.antt`: top-level
  specifications, the ruleset of the default tactic, and loop invariants with
  termination measures.
- `BUILD.bazel`, `run.sh`, `platform_smoke.py`: Bazel targets and native CLI
  behavioral smoke script (Linux/Windows/macOS).

## Proof scope

### 1. Enforced directly on `.rt` code by `cargo-rattle prove`

- All **41 `#[total] pub fn` kernels** across `src/proved_core.rt` (16),
  `src/json.rt` (13), `src/solver.rt` (11), and `src/main.rt` (1) carry exact
  functional `ensures` contracts checked by `cargo-rattle strength --deny-loose`
  (41 fixed, 0 loose, 0 open).
- `src/bigint.rt`: 73 of its 87 functions have an `ensures` (not `parse_bytes`,
  `to_decimal`, `to_str`, `from_i64`, the digit printers and `clone`). Most say
  the exact value. `Nat::gcd` says less: its result divides both numbers and is
  positive when one of them is, which returning 1 would also meet.
- `src/poly.rt`: algebraic contracts for the polynomial and interval methods.
  Read them for what they say:
  - `gcd` says that `g` vanishes at exactly those Gaussian rational points where
    both arguments vanish. That is not divisibility: 1 meets it for
    `gcd(x^2 - 2, x^2 - 2)`.
  - `squarefree_factors` says that each factor is non-constant with multiplicity
    at least 1, not that the factors multiply to the polynomial.
  - A result of `None` promises nothing, so the contracts speak only about the
    answers that are given.
  - `root_bound` says that its answer satisfies the strict Cauchy bound, not
    that it is the smallest such power of two.
  - `Interval` and the enclosures say that the interval holds the value, and
    `segment_ray_code` says which crossing code a segment has.
- `src/solver.rt` enforces `Budget` (`ghost bounded: work <= max_work`),
  `Budget::tick`, `contour` (`max_work` preservation), `RectBox::{width,height}`,
  `rbox_corner`, `rect_disjoint`, `edge_point`, `check_segment_enclosure`
  (segment bounding boxes without zero), `polys_coprime` (no shared Gaussian
  rational root), `verify_side_grid`, `verify_contour` (non-degenerate box, 4
  sides, strictly increasing `[0,1]` grids, and no zero at a Gaussian rational
  point of any of the 4 sides), `verify_all_root_boxes_valid`, `verify_all_roots_disjoint`,
  `verify_factors_header_distinct`, `verify_factors_and_build_products` (monic,
  square-free and pairwise-coprime factors at Gaussian rational points),
  `verify_root_contours_and_factors`,
  and 6-clause postconditions on both `verify` and `isolate` (schema/bits/bound/
  work metadata, root-box bounds/precision, pairwise open-interior disjointness,
  distinct positive factor multiplicities, monic factors, square-free and
  pairwise coprime at Gaussian rational points, and factor contours without a
  zero at a Gaussian rational point, with matching factor attribution).
- Only `read_input_bytes`, `write_all_fd`, and `main` in `src/main.rt` are
  marked `#[unconfined]` for file/stdio system calls.

### 2. Standalone AnTT lemmas (not invoked by `.rt` contracts)

`proofs/Json.antt` also states facts about the JSON specifications (hex digits,
UTF-16 surrogates, leading zeros) that no `.rt` contract uses.

Whole-program verdict coverage and its trusted base are as documented in
`rattle/docs/WHAT-IS-PROVED.md` and `rattle/docs/THREAT_MODEL.md`.

## Build, prove, and test

```sh
cargo-rattle prove --offline --no-cache
cargo-rattle strength --offline --deny-loose
cargo-rattle test --offline
./target/prove/bin/poly_roots self-test
python3 -B platform_smoke.py --target linux-x86_64 ./target/prove/bin/poly_roots
echo '{"coefficients":[1,0,0,0,1],"bits":12}' | ./target/prove/bin/poly_roots solve - > cert.json
./target/prove/bin/poly_roots verify cert.json
```

Unit tests (`cargo-rattle test --offline`) include explicit regression coverage
for one forged certificate for each of four properties that `verify` checks and no
contract states (the winding numbers, the product of the factors, the root bound, and
that no root is missing), multi-limb coefficients above `2^64`, denominator-sensitive `exact_det_sign`
cases across four distinct prime denominators, forged duplicate-box and
oversized-box certificates, degenerate boxes in `verify_contour`, oversized
factor degrees rejected before GCD, large-coefficient root bounds
(`P(x) = x - 2^8191`), and strict RFC 8259 JSON escapes, leading-zero
rejection, duplicate-key rejection, and unknown-key rejection.
