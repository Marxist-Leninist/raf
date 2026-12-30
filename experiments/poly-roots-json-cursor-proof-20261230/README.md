# JSON cursor proof refinement (experimental)

Basis: exact polynomial_roots source 8858553cf6ec7995d9985cd2a27a6ad37c0c812f (frozen upstream PR #1216 head at qualification). This branch extends cursor contracts, mathematical list helpers, and tests; Parser method bodies are unchanged.

The isolated package uses the same crate/module names and exact extracted Parser::new, peek, bump, skip_ws, parse_literal bodies, plus original verified whitespace and byte-slice equality functions and loop invariants. Contracts cover EOF/out-of-bounds behavior, checked cursor arithmetic, input bytes preservation on all mutating operations, bounded exact literal matching and unchanged cursor on refusal. Literal matching is prefix recognition at a supplied cursor, not whole JSON validity. Two list lemmas prove absent element implies out-of-bounds and drop i(take(i+n) bs)=take n(drop i bs), linking the actual slice interval to conventional prefix specification.

Qualification: official Foundation Preview4 supplied proof kit, guarded one CPU/4 GiB VAS, five steps, 22.4499s wall, sampled peak920532 KiB. Actual ordinary theorem and test theorem, proved native witness exit42 (black_box runtime cursor), one actual package test passed. No-bump and always-match body mutants failed named proof goals RC101. 197478 finite independent reference comparisons. The checker/logic/library kit is trusted; compiler noted insufficient O3 tables, no optimized performance claim.

Five-file source patch applied cleanly to exact frozen full solver files, which now contain the qualified annotations, direct interval spec, list lemmas and regression test. No logic axioms, weakened guards, production or upstream change. Full integrated solver proof has NOT been re-run: only exact extracted package qualified here. parse_value/parse_json, Unicode/scalar grammar, recursive AST/schema and solver verification remain separate. No general parser/compiler/kernel/ABI theorem.

Reproduce with the existing official Preview4 kit:
```sh
cd isolated
cargo-rattle prove --offline -j 1 --no-cache --compiler /path/to/preview4 --target-dir target-qualified
./target-qualified/prove/bin/poly_roots  # expected exit42
cargo-rattle test --offline -j 1 --compiler /path/to/preview4 --target-dir target-tests
cd ..
python3 oracle.py
```
In separate copies of isolated/src/json.rt, recreate negative controls by replacing `self.pos = self.pos.checked_add(1)?;` with `self.pos = self.pos;`, or replacing `if bytes_eq_slice(&self.bytes[self.pos..end], lit) {` with `if true {`. Each independently must fail its named cursor/exact obligation.
