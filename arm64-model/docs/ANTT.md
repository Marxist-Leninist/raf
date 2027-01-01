# The model in AnTT: how two people split it

`antt/` holds the same model as `A64/` in AnTT, checked by `antt check antt/src` (the project file mounts `../../antt/lib`).
The Lean model stays the reference until the AnTT one replays the same recordings and passes the same tests. Both read the one
`test/hardware/cases.tsv`.

## What is there

| Module | What it holds | Who |
|---|---|---|
| `Word` | a word is a native number below 2^64; `wadd`, `wsub`, `wmul`, `wnot`, `shl`, `field`, `msb`, `sext` | 1 |
| `Insn` | all 112 forms, **generated** from `A64/Insn.lean` by `tools/lean2antt_insn.py` (`--check` fails when they differ) | 1 |
| `State` | `Flags`, `State`, `readReg`/`writeReg`, `readRegSP`/`writeRegSP`, `readMem`/`writeMem`, `nextPc` | 1 |
| `Decode`, `Encode` | the forms that `Exec` has, with the tests in the same order as the Lean ones | 1 for the forms of `Exec`, 2 for the forms of `ExecFloat` |
| `Exec` | integer, branch, memory: 28 forms today (`ldur` and `stur` in 64 bits only) | 1 |
| `Frame` | one theorem for every function with the frame that the Mac branch's backend writes: any size below 2^24, 0 to 7 saved registers, any body that leaves the saved words alone (below) | 1 |
| `StackCheck` | the words in front of that prologue, both ways (`checkFits`, `checkShort`), and `framedEntry`: `framed` from the first word of a function | 1 |
| `ExecFloat` | floating point, vector, atomic (today empty) | 2 |
| `Step` | `step`: fetch, `decode`, then `exec`, else `execFloat` | 1 |
| `Replay`, `Cases` | one theorem for each row of `cases.tsv` that the model has, proved by `refl`; `Cases` is **generated** by `tools/gen_cases.py` | 1, and 2 adds names to `IMPLEMENTED` as forms arrive |

## The agreement

1. **A word is a `ℕ` below 2^64.** Every operation of `Word` returns such a number if its arguments are. A field that is
   a `Fin n` in Lean is a `ℕ` below `n` here; `decode` makes only such numbers, so `exec` need not check.
2. **`State` is the record of `State.antt`**, with the same fields as the Lean one: `regs`, `sp`, `pc`, `code`, `mem` (bytes), `flags`, `vregs`
   (a 128-bit register as a number). Person 2 may add a field (an exclusive monitor, FPSR) only by editing `State` and `Replay.check` in one
   pull request that person 1 reads.
3. **Both halves have one shape: `State → Instr → Option State`.** `none` means "not a form of this module". `Step.stepInstr` tries `Exec.exec`, then
   `ExecFloat.execFloat`. A form must be answered by exactly one of them. A form with a case in neither gives `none` from `step`, which is
   never mistaken for a result.
4. **The case for a form in `ExecFloat` is the Lean case**, line for line: the same helper names where there is a helper
   (`float1`, `float2`, `compareFlags`, `toRegister`, `widthOf`), in a module of its own (`Float.antt`) that person 2 writes.
   The floating-point arithmetic works on `ℕ` as in `A64/Float.lean`; there is no machine float in AnTT.
5. **`decode`** gets one test in `Decode` for each new form, in the order of the Lean `decode`, and `Encode` the round trip. A word of
   a form that is not decoded gives `none`; `Cases.antt` ends with a comment that names the rows not replayed yet.
6. **`Replay.check` compares x0 to x30, SP, PC, NZCV and the 32 words of the window.** It does not compare `vregs` yet. Person 2 extends it
   to compare them (and the floating-point rows, whose registers `gen_cases.py` has to print as `v` pairs) in the same pull request that brings the first
   floating-point form.
7. **A definition that a test must run is `abbrev pub`**, or `unfoldable pub` when it is recursive or large (`decode`). A theorem that goes
   through `decode` says `unfolding decode`.

## Where it stands

All 35 rows of `cases.tsv` replay by `refl` (22 integer rows, 5 branches and 8 loads and stores). They cover 21 of the 25 forms in `Exec`.
There is no row for `subImm`, `subsImm`, `ret` or `ubfm`. The tests in `Ubfm.antt` check both directions of the unsigned bitfield operation.
A wrong rule is found when `wsub` is turned into an addition.
Seven more rows, in `CasesEmu.antt`, were recorded under an emulator (qemu-user), not on a chip. One is a `subs` of equal values, where only the carry-in of a subtraction sets C: the 35 rows hold no such case, and without it a model that ignored the carry-in was accepted. Six are of `sub` with a shifted immediate, `ldur` and `stur`, which have no row from a chip yet.
The recordings for further forms come from `inputs.py` and `record.c` and need the comparison on a chip (`a64-compare`),
which the AnTT model has no reader for yet. The next step for person 1 is the remaining forms of `Exec` (shifts, signed bitfields, multiplication, selects, partial loads
and stores, the extended-register forms, `tbz`, logical immediates), each with its Lean test ported; for person 2 the whole of `ExecFloat` and `Float`.

## Checking it

```sh
cd arm64-model
python3 -I antt/tools/lean2antt_insn.py --check
python3 -I antt/tools/gen_cases.py --check
antt check antt/src
```

The first run was made with the preview 2 build of `antt` (`ghcr.io/rattle-foundation/antt`); check it again with the `antt` built from this tree.

## What the tool prints and what a person writes

`antt/tools/symexec.py` runs the words of a function symbolically and prints the states, the proof that `runN` reaches the last, the value of every
register and of sp at the end, "every other register is as before", the loads that come back from the stack, the words that a path left on the stack (`Slot` facts, for a path that
stops before the `ret`), and "memory is unchanged outside the window", for each path through the function. A `bl` is followed into the callee, and the `ret` that comes back is
taken as a jump to the word after the `bl`, so a function that calls another one is one path (the pass of the loop of `sum`, with its two calls of `add`, is 39 steps and one path).
`tools/sym_all.py` holds the calls (the three parts of `sum` for the faulty bytes and for the mended bytes, `largest` for both) and `--check` compares what it would print with the
files. Nothing it prints is trusted: `antt check` checks it, and `tools/planted.py` changes a printed line and expects the refusal. It does not follow a loop by itself: the loop is
cut at its head, the pass is one path, and the induction over the passes is `LoopGen.antt`, written once for every function with a loop of one fixed length. A person gives the
specification, the hypotheses about the start state, the invariant of the loop head and how the paths join (`LargestTheorem.antt`, `SumTheorem.antt`).

`sum` for the faulty bytes (`SumTheorem.antt`, 153 lines) and for the mended bytes (`SumFixedTheorem.antt`, 168 lines) are each the invariant, the room and the step counts by hand,
on top of 57 shared lines (`LoopGen.antt`). The hand-written parts that they replace came to 858 lines (`SumAdd`, `SumPro`, `SumLoop`, `SumInd`, `SumExit`, `SumTheorem`).
The same statement, `Convention`, is proved for the mended bytes (`SumFixedTheorem.antt`, `LargestFixedTheorem.antt`) and refused for the faulty ones
(`tools/plants/PlantConv.antt`, `PlantLargestConv.antt`: `tools/planted.py` expects the refusal). Every one of these theorems has the premise
`align : s.sp % 16 ≡ 0` in its `Start`: a load or store through SP stops the model when SP is not a multiple of 16 (`spFault` in `Step.antt`), so
`stepAt`, `blockCons` and `runBlock` ask for it word by word (`SpOk`, `AlignedAlong`), `tools/symexec.py` prints the evidence for each word that uses SP
(`aligned-ok`, from the `halign` field of the `...Hyp` record and the SP offset it tracks), and the frames keep the alignment because each of their SP
changes is a multiple of 16. `SpAlign.antt` has the cases, `tools/sp_tie.py` compares the list of forms with `baseOf` in `A64/Exec.lean`, and
`tools/planted.py` takes the check out in three ways and expects each to be refused.

`tools/scale.py` measures how the tool and `antt check` grow with the length of a function.

## Keeping the words of the programs current

The modules that hold a program's words are written by `tools/check_programs.py --write` from what a compiler builds, never by hand. Those of
`main` (Linux and macOS), the mended `sum` and `largest` and the wrapping example are the words that the compiler of `test/mac-joined-3` at
`3e22653e68` builds. `SumCode` and `LargestCode` stay as they are: they are the faulty words from before the mend of #192. The words of a call
or a branch into the runtime move whenever the runtime changes size, so a compiler with the backend should be checked on every change:

    RATTLE=/path/to/rattle python3 -I tools/check_programs.py --require

`--require` makes a compiler without the ARM64 backend a failure, so that a skip is never read as a pass.

## The frame of every function (`Frame.antt`)

`framed` is about a shape of code, not one program. The shape is what the ARM64 backend on the branch `test/mac-joined-3` writes around
a function body (`compile_function` and `Statement::Return` in `emit.rt`, `preserve` in `buf/promote.rt`; `main` has no ARM64 backend yet):
`stp x29, x30, [sp, #-16]!`, `mov x29, sp`, one or two `sub sp, sp, #n`, the saves of x19 to x25 below x29, the body, the restores,
`mov sp, x29`, `ldp x29, x30, [sp], #16`, `ret`. For every frame size from 64 below 2^24 in steps of 16, every number of saved registers
and every state whose SP is a multiple of 16, the call returns to x30 with sp and x19 to x29 as before, if the body does what `Body` asks:
it reaches the epilogue and leaves x29, the frame record, the save slots, the code and the unsaved callee-saved registers as they were.

It assumes that about the body; `framed` proves it of no code that the compiler writes between the two. It does not cover frames of
16 MiB and more, or a function with another entry. It is about one thread, takes the alignment of SP
at entry from the caller, and says nothing about signals or how macOS starts `main`. The words are written down in `Frame.antt` by hand: that
they are the backend's is not proved. `tools/frame_scan.py IMAGE` lists the
functions of a whole image whose frame is not of this shape. In the `rattle` that CI built for macOS from `test/mac-joined-3` at
`d38814e0a3` it finds 216,956 frames and 28 that are not of the shape, and no `ret` behind the pop of a frame record with other
restores than the saves of its frame. 18 of the 28 push the frame record and reserve nothing, 10 start with `sub sp` and then
`stp x29, x30, [sp...]`. The tool does not say whether those 28 keep the calling convention, and it does not look at a body.

### From the first word of a function (`StackCheck.antt`)

In front of the prologue stands the stack check (`check_stack` in `buf.rt`): `sub x9, sp, #n` (two words from 4096 on), `cmp x9, x28`,
`b.ge` over the next word, and a `b` to the routine that reports the overflow; n is the frame size and 16. `checkFits`: with
x28 + n at most SP, the call goes on at the prologue. `checkShort`: with SP below x28 + n, SP below n included, it takes the `b` and
lands where its offset says. Either way only x9, the flags and the PC change. Both ask for SP and x28 below 2^63, and neither says who
sets x28 or what the overflow routine does. `framedEntry` puts the check in front of `framed`.

`SumFramed.antt` and `LargestFramed.antt` prove the mended `sum` and `largest` (the words of a build for aarch64 Linux) through
`framedEntry`: the result and `Convention`, from the function's first word to its return. What is shown for one of them is its body,
which for `sum` is a loop with two calls of `add`; the symbolic runs printed for that are 228 lines for `sum` and 233 for `largest`,
against 676 and 819 for the theorems that walk the frame themselves. The part written by hand is not shorter. The older theorems
(`SumFixedTheorem.antt`, `LargestFixedTheorem.antt`) also cover the call, and say more: that memory is unchanged outside the stack
window. The new two say nothing about memory.
