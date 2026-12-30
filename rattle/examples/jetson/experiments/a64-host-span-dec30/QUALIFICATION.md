# Actual qualified scope

Pinned frozen RAF main b9fa30ac5372bfa910a9bd6649e6e784bd674af7; exact source 7 blobs and 10 anchors. Source-linked arithmetic guard, not actual ARM machine code, CPU, OS, MMU/driver or Jetson hardware proof. The independent oracle checks per-byte modulo-64 address model against arithmetic interval admission.

Preview4 Rattle toolchain commit 9e57822798fe1ee3dd8db771fc9cd88ac631c053, binary SHA256 92172bca5632c6940f13a93da7af946df35c637191c1d41e501b0d5a80ff3570. Actual positive result RC0 30.997671472s including kit check, 884144KiB sampled group RSS. Native x86_64 smoke exit42; software model code checks integer class, size, immediate offset, supplied base, SP alignment, buffer provenance, buffer and byte address range. Exact mathematical Some/None statement covers all u32 words and u64 pointer inputs, including buffer end exactly 2^64. Existing pinned Lean store_byte/store_outside theorem requires address+width<=2^64; this checked arithmetic is a source-linked complement, not an actually checked Lean cross-language binding.

Theorem SHA256 58408c6f4ff286572a3d2764141dc7389ae4cdcee3f63ec140ea280664ae13fb; crate typing f14eeb8234c77f381396639d123f0f85a8d2d5c3f7972ae25c7642452fba6228; native ELF/verdict c79dc95a35fb78514143291e81d3ea67c220c1f7bfa13c8d93c014e6e88b5ef0; exact source63293a0ee4ac325a9b98f741e4437bf78e93315eb8ccda06da7dc9a5bd926a90; spec8c7fe69ddbcb3e5995b7f6d5ece1ea9d3876e1270f794cd14d55fe4a5cae2165.

Actual false native source controls:
- omit last byte, RC101, 20.946069097s, 667408KiB. Both cast-result and exact returns clause fail. Generated address-wrap witness word0xb9000400, base=2^64-4, start1, len2^64-1, size4, address=2^64. Another witness word0xf9000000 base16,start1,len15, width8, starts at end.
- omit SP alignment guard, RC101, 18.049256041s,666560KiB. Generated exact return counterexample word0xf90003e0, base1,start0,len10, width8, rn31, misaligned SP. Independent bit-field decode confirms all three generated witnesses exact-admission=false.

Independent actual oracle: 99,334 cases, 65,846 admitted and 33,488 rejected; 246,752 modeled byte checks. Four independent oracle mutants differ 10,33,016,186,73,710 times (omit-SP, omit-last, ignore buffer-end wrap, unscaled immediate). No wall timing claim for CPU hardware.

Resource guard 1 CPU,4GiB AS, sampled group <=990000KiB, host available>=8GiB, wall <=100s. No paid compute/install or live edits. Physical Cortex-A78AE, MMU, tagging/TBI/permissions, actual ARM backend and instruction execution, concurrency/memory ordering and device/OS correctness remain outside scope.
