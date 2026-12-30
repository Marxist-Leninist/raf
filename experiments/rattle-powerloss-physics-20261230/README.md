# Formally Proved Rattle Electrical Power-Loss Physics & Coupled Linux 6.1 KVM `ext4` Verification

Pure Rattle (`#![dialect(Rattle)]`, zero `unsafe`, zero axioms, zero `--unproved`) fixed-point electrical power-loss, DC-DC buck regulator, capacitor ESR discharge, Jacobi voltage-collapse, and sector-level storage durability simulator, coupled to a real Linux 6.1 KVM QEMU `ext4`/`jbd2` NBD power-cut & torn-sector fault-injection harness.

> **Scope & Honesty Boundary:** All physical cuts in this experiment were simulated in software/KVM against disposable 32 MiB `ext4` disk images (no physical wall-plug pull or production disk was touched). The formal Rattle proof certifies the x86-64-v3 binary `powerloss_physics` against its contracts and constructive AnTT specs under the Preview 4 proof kit (`cargo-rattle prove`); the QEMU `ext4` matrix empirically tests real Linux 6.1 `ext4` + `jbd2` recovery under NBD fault injection parameterized by the proved binary's holdup timings.

## 1. Exact SI Fixed-Point Physics Model (`powerloss_physics/src/physics.rt`)

All 17 `#[total]` kernels execute in overflow-free `u64` fixed-point SI units:
- **Capacitor energy:** $E_{\text{pJ}} = \lfloor C_{\mu\text{F}} V_{\text{mV}}^2 / 2 \rfloor$ (exact: $1\,\mu\text{F}\cdot(1\,\text{mV})^2 = 1\,\text{pJ}$).
- **Regulated load & DC-DC buck input power:** $P_{\text{in}} = \lceil 1000(P_{\text{idle}} + P_{\text{bg}} + P_{\text{write}}) / \eta_{\permille} \rceil$.
- **Nonlinear ESR quadratic & Jacobi collapse limit:** $R_{\text{ESR}} I^2 - 1000 V_c I + 10^6 P_{\text{in}} = 0$, feasible iff $4 R_{\text{ESR}} P_{\text{in}} \le V_c^2$, solved via proved exact integer square root `isqrt_mv2`.
- **ESR Joule heat loss & ODE step:** $P_{\text{ESR}} = \lceil I^2 R_{\text{ESR}} / 10^6 \rceil$, $\Delta V_{\mu\text{V}} = \lceil 1000\, I_{\text{mA}}\, \Delta t_{\mu\text{s}} / C_{\mu\text{F}} \rceil$.
- **Sector-level write interruption & commit recovery:** classifies each physical sector window $[t_0, t_0+\Delta t_{\text{sec}})$ against $t_{\text{holdup}}$ into `UNWRITTEN`, `TORN_PARTIAL` (with exact partial byte offset), or `DURABLE`, and proves `barrier_ack_recovery_guaranteed` (zero torn corruption and zero phantom-ACK loss whenever barrier admission holds).

## 2. Formal Verification & Mutant Rejection Receipts

| Check | Verdict | Evidence |
| :--- | :--- | :--- |
| `cargo-rattle check --offline` | PASS (0 warnings) | Preview 4 Linux toolchain |
| `cargo-rattle test --offline` | 1/1 PASS | `physics::test_physics_exact_identities` |
| `cargo-rattle prove --offline --no-cache` | **Proved `powerloss_physics`** (`rc=0`, 5 steps, 28.3s) | Whole-program x86-64-v3 ELF SHA-256 `8d49a0e974a2db28e740740a4e8f8347a941e67645818925877e19857be9cc3f` |
| Standalone AnTT laws (`proofs/Lib.antt`) | **7/7 proved** (0 axioms) | Energy monotonicity, $V_{c,\min} \ge V_{\text{UVLO}}$, barrier safety, unbarriered phantom-ACK witness, sector exhaustiveness |
| `cargo-rattle strength --offline --deny-loose` | **0 loose** (`13 fixed, 0 loose, 5 open`, 40.8s) | `receipts/strength.txt` |
| Negative proof mutant suite (`run_mutants.py`) | **5/5 REJECTED** (`rc=101`) | `receipts/mutants.json` (dropped ESR, wrong Jacobi factor `2` vs `4`, torn boundary off-by-one, broken barrier gate, `isqrt` off-by-one) |
| Proved ELF `--self-test` | `SELF_TEST_PASS` | `receipts/proved_self_test.txt` |

## 3. 300-Point Phase-Diagram Sweep (`receipts/proved_sweep.json`)

Across 10 capacitances ($47\text{–}4700\,\mu\text{F}$) $\times$ 6 ESRs ($20\text{–}1200\,\text{m}\Omega$) $\times$ 5 background loads ($0\text{–}20\,\text{W}$):
- **PLP admission soundness:** `94 / 94` admitted configurations survived cleanly (**100% survival, 0 false admissions**).
- **Barriered vs unbarriered ACKs:** **0 / 300** phantom-ACK data losses with barriers vs **193 / 300** without barriers.
- **Jacobi ESR voltage-collapse singularities caught:** `10 / 300`.
- **Mid-metadata sector tears caught:** `13 / 300`.
- **ODE energy conservation:** $\Delta E_{\text{cap}}$ matched integrated $E_{\text{buck}} + E_{\text{ESR}}$ within **0.02%–1.05%** across all 9 hardware profiles (`receipts/proved_profiles.jsonl`).

## 4. Coupled Real Linux 6.1 KVM QEMU `ext4` Matrix (`receipts/qemu_ext4_receipt.json`)

16 trials executed on real Linux `6.1.0-59-amd64` KVM (`ext4`, `data=ordered,barrier=1`) backed by a Python NBD fixed-newstyle server injecting exact Rattle-computed holdup & 512-byte torn-sector cuts:
- **Atomic barriered commit (`write -> fsync(file) -> rename -> fsync(dir) -> ACK`, 10/10 trials):** **0** phantom ACKs, **0** torn corruptions (`3/3` post-ACK cuts recovered byte-exact `NEW` even on consumer no-PLP and 0 µs 5V Jacobi collapse; `7/7` pre-ACK mid-flush cuts recovered byte-exact `OLD`).
- **Unbarriered ACK (4/4 trials on consumer no-PLP, severe aging, 22W brownout, 5V Jacobi collapse):** **4/4 `PHANTOM_ACK_LOST`** (acknowledged write vanished after journal replay).
- **In-place overwrite (2/2 trials on consumer no-PLP & marginal 11.2V):** **2/2 `CORRUPT_TORN_WRITE`** (silently corrupted half-new/half-old `state.dat` with neither OLD nor NEW SHA-256, even while `e2fsck -fn` returned `rc=0`).
