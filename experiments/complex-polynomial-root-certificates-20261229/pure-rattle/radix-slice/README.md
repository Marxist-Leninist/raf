# Verified arbitrary-length radix slice multiplication

Rattle Preview 4 x86-64 Linux: multiply a mutable little-endian radix-2^64 slice by one u64 word, returning the high carry. Contract: new value + carry * B^length = old value * factor, with length preserved and every limb in range. The loop invariant is proved for every supported slice length, not bounded to the runtime fixture. This is an arbitrary-length representation on a finite machine, not general two-bigint multiplication, rational arithmetic or a full polynomial solver.

Whole-package and executable qualification: 5 proof steps, compiler 23.5 s, wall 33.188 s; executable returned 42, runtime test 1/1. Mutant replacing propagated carry by zero rejected by the actual proof checker at the preservation obligation. Qualification cap: one CPU, 4 GiB virtual, group RSS < 990000 KiB. Executable was built without O3 due to the virtual address cap. The proof kit, compiler checker and platform remain trusted; this is not a verification of that checker or hardware.

The local limb facts and proof patterns are adapted from the released Rattle core (Apache-2.0; copyright retained). See source and receipts. Full dynamic integer/rational solver requires additional semantic proofs. No upstream full solver claim.
