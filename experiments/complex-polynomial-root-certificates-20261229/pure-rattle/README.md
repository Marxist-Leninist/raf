# Pure-Rattle arbitrary precision foundation (work in progress)

Radix 2^64 little-endian words. Four native scalar kernels are fully proved at their stated preconditions: add with carry, subtract with borrow, multiply-add of two words and two addends (full u128 intermediate), and two-word division by a nonzero word when high < divisor. Whole native limb-core package proved in Preview 4 on Linux x86-64, 5 steps, reported 23.4s, guarded wall35.166s peak880692KiB; native executable exit42; 3/3 tests; all four deliberate wrong implementations refused theorem generation. No fixed bound on the number of words in the dynamic runtime.

The separate pure Rattle `bigint-runtime` package uses those exact four kernels, dynamic Vec storage, schoolbook multiplication, arbitrary-divisor binary long division, Euclidean GCD, signed magnitude arithmetic and reduced rationals. It has no Python runtime dependency. Actual native compile succeeded after adding required Drop derives, 3/3 package tests and 750 independent differential CLI checks against Python integers/Fraction, including 4,096-bit input integers and 512-bit rational operands. Invalid syntax and zero division reject. The CLI is a checked unproved build, not a whole-program arithmetic proof; it contains four contracts whose corresponding scalar implementations have been separately proved, but its dynamic-vector operations and parsing are not yet proved.

Run:
```
cd limb-core
cargo-rattle prove --offline -j 1 --no-cache --compiler /path/to/verified-preview4-kit
cargo-rattle test --offline -j 1 --compiler /path/to/verified-preview4-kit
cd ../bigint-runtime
cargo-rattle build --offline -j 1 --compiler /path/to/verified-preview4-kit
python differential.py target/debug/bigint_runtime
```

The next boundary is a formal model for limb sequences, inductive loop invariants and dynamic arithmetic, followed by rational complex interval Horner, polynomial gcd/square-free decomposition and the whole root isolation solver. The existing exact host solver is the independent oracle. No claim of completed pure-Rattle solver or full machine-code proof yet. No upstream PR until qualification. Apache-2.0.

