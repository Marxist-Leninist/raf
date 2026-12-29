"""Build & formally prove SG_ANTI_SELF_LOCK_V1 Rattle guard checker (0 axioms, 0 --unproved)."""
from pathlib import Path
import ctypes
import hashlib
import json
import os
import subprocess
import time

os.chdir(Path(__file__).resolve().parent)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

home = Path('/var/tmp/rattle-cdylib-verdict-20261225')
compiler = home / 'rattle-cdylib'
profile = Path('/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json')
logic_root = Path('/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out')
core = home / 'dblock_proved'
host = home / 'repo/rattle/logic/linux/host/src'

logic = ['--checked-logic', logic_root / 'vchk_fresh', '--logic-hashes', logic_root / 'verdict.hashes']
for name, folder in json.loads(profile.read_text())['logic']:
    logic += ['--logic', name + '=' + folder]
logic += ['--logic', f'RattleLinuxHost={host}']

unit = ['--threads', '1', '--crate-name', 'anti_self_lock', '--library-crates', 'core']
interface = ['--interface', core / 'core.rti']
theory = [*unit, *interface, '--contracts', core / 'core.contracts', *logic, '--antt', 'Lib.antt=Lib.antt']
verdict = [compiler, 'verdict', '-O3', '--no-fallback', *unit, *logic]

receipt = {
    'schema': 'sg.rattle.anti-self-lock.v1',
    'scope': 'Formally proved Anti-Self-Locking Guard Checker (0 axioms, 0 --unproved): guard admission, liveness/deadlock-freedom, fail-open owner/delegated access, and cross-guard mutual-lock check.',
    'all_verified': False,
    'unproved_flag_used': False,
    'commands': [],
    'mutations': [],
    'sha256': {p: sha(p) for p in ('anti_self_lock.rt', 'Lib.antt', 'build_anti_self_lock.py')},
}
receipt['sha256'].update({
    k: sha(v) for k, v in [
        ('compiler', compiler),
        ('core.theorem', core / 'core.theorem'),
        ('core.contracts', core / 'core.contracts'),
        ('logic_hashes', logic_root / 'verdict.hashes'),
    ]
})

def run(name, cmd, bad=False):
    start = time.monotonic()
    proc = subprocess.run([str(x) for x in cmd], text=True, capture_output=True, timeout=120)
    row = {'stage': name, 'rc': proc.returncode, 'seconds': round(time.monotonic() - start, 3)}
    (Path(name + '.log')).write_text(proc.stdout + proc.stderr)
    print(json.dumps(row), flush=True)
    if bad:
        combined = proc.stdout + proc.stderr
        if proc.returncode != 1 or ('has goals that its tactic' not in combined and 'goal does not follow' not in combined):
            raise RuntimeError(f'negative mutant {name} did not reject as expected: ' + combined[-1500:])
        receipt['mutations'].append(row)
    elif proc.returncode:
        raise RuntimeError(f'build stage {name} failed (rc={proc.returncode}): ' + (proc.stdout + proc.stderr)[-2000:])
    else:
        receipt['commands'].append(row)

run('theorem', [compiler, 'theorem', *theory, '--output', 'anti_self_lock.theorem', 'anti_self_lock.rt'])
run('typing', [compiler, 'typing', *theory, '--output', 'anti_self_lock.typing', 'anti_self_lock.theorem'])
run('verdict', [*verdict, '--output', 'anti_self_lock.elf', core / 'core.theorem', 'anti_self_lock.theorem'])
run('execute', ['./anti_self_lock.elf'])
run('bodies', [compiler, 'bodies', *unit, *interface, '--codegen-interface', core / 'core.rtc', '--output', 'anti_self_lock.rtb', 'anti_self_lock.rt'])
run('object', [compiler, 'object', '-O3', '--no-fallback', *unit, '--output', 'anti_self_lock.rto', 'anti_self_lock.rtb'])
run('imports', [compiler, 'imports', '--library', '--crate-name', 'anti_self_lock', '--output', 'anti_self_lock.o', core / 'core.rto', 'anti_self_lock.rto'])
run('shared_base', ['cc', '-shared', '-Wl,-z,nodelete', 'anti_self_lock.o', '-pthread', '-o', 'base.so'])
run('shared_verdict', [*verdict, '--image', 'base.so', '--output', 'librattle_anti_self_lock.so', core / 'core.theorem', 'anti_self_lock.theorem'])

# Exhaustive native ABI verification across ALL Boolean truth-table inputs
lib = ctypes.CDLL(str(Path('librattle_anti_self_lock.so').resolve()))

fn_guard = lib.anti_self_lock_guard_admit
fn_guard.argtypes = [ctypes.c_uint8] * 8
fn_guard.restype = ctypes.c_uint8
guard_bits = []
for v in range(256):
    f = [(v >> (7 - i)) & 1 for i in range(8)]
    en, bo, bdr, bse, hoo, hdo, bir, brc = f
    exp = 1 if (en == 0 or (bo == 0 and bdr == 0 and hoo == 1 and (bse == 0 or hdo == 1) and bir == 0 and brc == 0)) else 0
    act = int(fn_guard(*f))
    if act != exp:
        raise RuntimeError(f'guard_admit mismatch on {f}: act={act} exp={exp}')
    guard_bits.append(str(act))

fn_live = lib.anti_self_lock_liveness_admit
fn_live.argtypes = [ctypes.c_uint8] * 5
fn_live.restype = ctypes.c_uint8
live_bits = []
for v in range(32):
    f = [(v >> (4 - i)) & 1 for i in range(5)]
    cel, ocu, dcu, rbl, rrbo = f
    exp = 1 if (cel == 0 or (ocu == 1 and rrbo == 0 and (rbl == 0 or dcu == 1))) else 0
    act = int(fn_live(*f))
    if act != exp:
        raise RuntimeError(f'liveness_admit mismatch on {f}: act={act} exp={exp}')
    live_bits.append(str(act))

fn_acc = lib.anti_self_lock_access_admit
fn_acc.argtypes = [ctypes.c_uint8] * 5
fn_acc.restype = ctypes.c_uint8
acc_bits = []
for v in range(32):
    f = [(v >> (4 - i)) & 1 for i in range(5)]
    io, idel, irg, gwb, gsl = f
    exp = 1 if (gwb == 0 or ((io == 1 or idel == 1) and irg == 1 and gsl == 1)) else 0
    act = int(fn_acc(*f))
    if act != exp:
        raise RuntimeError(f'access_admit mismatch on {f}: act={act} exp={exp}')
    acc_bits.append(str(act))

fn_stk = lib.anti_self_lock_stack_admit
fn_stk.argtypes = [ctypes.c_uint8] * 4
fn_stk.restype = ctypes.c_uint8
stk_bits = []
for v in range(16):
    f = [(v >> (3 - i)) & 1 for i in range(4)]
    ga, gb, ab, ba = f
    exp = 1 if (ga == 1 and gb == 1 and ab == 0 and ba == 0) else 0
    act = int(fn_stk(*f))
    if act != exp:
        raise RuntimeError(f'stack_admit mismatch on {f}: act={act} exp={exp}')
    stk_bits.append(str(act))

tables = {
    'anti_self_lock_guard_admit': ''.join(guard_bits),
    'anti_self_lock_liveness_admit': ''.join(live_bits),
    'anti_self_lock_access_admit': ''.join(acc_bits),
    'anti_self_lock_stack_admit': ''.join(stk_bits),
}
Path('anti_self_lock_tables.json').write_text(json.dumps(tables, indent=2, sort_keys=True) + '\n')

# 5 negative soundness mutants — EVERY one must be rejected by Rattle's AnTT prover (rc=1)
src = Path('anti_self_lock.rt').read_text()
mutants = [
    ('mutant_allow_owner_lockout', '        && blocks_owner == 0\n', ''),
    ('mutant_allow_delegated_routine_block', '        && blocks_delegated_routine == 0\n', ''),
    ('mutant_allow_self_lock_trapdoor', '        && (blocks_self_edit == 0 || has_delegated_override == 1)\n', ''),
    ('mutant_allow_bootstrap_deadlock', '        && recovery_requires_blocked_op == 0\n', ''),
    ('mutant_allow_cross_lock', ' && a_blocks_b_unlock == 0', ''),
]
for mname, old, new in mutants:
    assert src.count(old) == 1, f'mutant {mname}: expected 1 occurrence of {old!r}, got {src.count(old)}'
    Path(mname + '.rt').write_text(src.replace(old, new, 1))
    run(mname, [compiler, 'theorem', *theory, '--output', mname + '.theorem', mname + '.rt'], bad=True)

receipt['sha256'].update({
    p: sha(p) for p in (
        'anti_self_lock.theorem',
        'anti_self_lock.typing',
        'anti_self_lock.elf',
        'librattle_anti_self_lock.so',
        'anti_self_lock_tables.json',
    )
})
receipt.update(
    all_verified=True,
    proved_functions=[
        'anti_self_lock_guard_admit',
        'anti_self_lock_liveness_admit',
        'anti_self_lock_access_admit',
        'anti_self_lock_stack_admit',
    ],
    native_boolean_cases=256 + 32 + 32 + 16,
    negative_mutants_rejected=len(mutants),
)
Path('anti_self_lock_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps({'ok': True, 'native_boolean_cases': 336, 'negative_mutants_rejected': len(mutants)}), flush=True)
