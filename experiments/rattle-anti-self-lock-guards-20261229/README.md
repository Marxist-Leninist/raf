# Rattle Anti-Self-Locking Guard Checker (`SG_ANTI_SELF_LOCK_V1`)

Formally proved in **Rattle + AnTT** (0 axioms, 0 `--unproved`) to prevent AI-authored security/policy guards from introducing **self-locking behavior** — locks so strict that neither the owner nor the owner's delegated agents can perform routine work, reload infrastructure, or undo/fix a broken guard.

## Proved Theorems (`anti_self_lock.rt`)

All 4 `#[total]` `extern "C"` predicates were proved with `rattle theorem` + `rattle typing` + `rattle verdict -O3 --no-fallback` (native ELF `anti_self_lock.elf` AND shared library `librattle_anti_self_lock.so` via `verdict --image`, **zero `--unproved`**):

1. `anti_self_lock_guard_admit` (256/256 native ABI cases verified):
   - `disabled_safe`: disabled guards cannot self-lock.
   - `no_owner_lockout`: rejects any active guard that blocks the owner.
   - `no_delegated_routine_lockout`: rejects any active guard that blocks owner-delegated agents on routine work.
   - `no_self_lock_trapdoor`: rejects any guard that blocks editing/disabling itself without an owner-delegated override.
   - `owner_escape_hatch_required`: every active blocking guard must expose an owner override/disable path.
   - `no_infra_reload_lockout` & `no_routine_cleanup_lockout`: rejects blanket blocks on `systemctl daemon-reload`, non-core `nginx`/web reloads, or routine scratch cleanup.
2. `anti_self_lock_liveness_admit` (32/32 native ABI cases verified):
   - `no_absorbing_lock`: rejects any lock state the owner cannot exit.
   - `no_bootstrap_deadlock`: rejects Catch-22 recovery deadlocks where fixing/upgrading the guard requires an operation blocked by the guard.
   - `no_delegated_trap`: rejects locks that trap delegated subjects out of routine work without an unlock path.
3. `anti_self_lock_access_admit` (32/32 native ABI cases verified):
   - `owner_never_self_locked` & `delegated_never_self_locked`: fail-open recovery for owner & owner-delegated subjects against a self-locking guard, while `external_still_blocked` preserves denial of unauthenticated/external callers.
4. `anti_self_lock_stack_admit` (16/16 native ABI cases verified):
   - `reject_cross_lock_ab` / `reject_cross_lock_ba`: rejects pairwise guard compositions where one guard blocks unlocking/fixing another.

## Negative Soundness Controls (5/5 Rejected by Rattle Prover)

Every mutant under `mutants/` fails `rattle theorem` with exit code `1` (`has goals that its tactic doesn't prove`):
- `mutant_allow_owner_lockout.rt`
- `mutant_allow_delegated_routine_block.rt`
- `mutant_allow_self_lock_trapdoor.rt`
- `mutant_allow_bootstrap_deadlock.rt`
- `mutant_allow_cross_lock.rt`

## Real Production Audit Receipts (`receipts/`)

- `rattle_audit_before.json`: Before-fix audit of `/opt/goddess/` caught `sg_chatgpt_guard_lock.py` failing both `rattle_admit` and `rattle_liveness` across 6 self-locking violations + 11 cross-lock pairs.
- `rattle_audit_after.json`: After disarming `sg_chatgpt_guard_lock.py` (`SG_CHATGPT_GUARD_LOCK_DISABLED = True`), all **12/12** guards and all pairwise stacks pass (`all_guards_pass: true`, `stack_admit_all_pairs: true`).
