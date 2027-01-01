-- SPDX-License-Identifier: Apache-2.0
import Darwin.StackGuard

/-! Two stack arguments of a Rattle-to-Rattle call on Apple silicon.
We assume the caller puts six parameters in registers and the next two at SP and
SP + 8 on entry. After the frame record is saved, their addresses are
FP + 16 and FP + 24. This is an internal calling convention.

The instruction words below are from a call with eight byte arguments,
returning g + h + h for the seventh and eighth. The guard uses 240 bytes
for the frame record and locals together. We start at the guard, after
the caller has placed the arguments. No claim about the loader or the
overflow handler is needed. -/
namespace Darwin.StackArguments
open A64

private def pushFrame (s : State) := exec s (.stp 29 30 31 3 126)
private def fp (s : State) := exec (pushFrame s) (.addImm 29 31 0)
private def locals (s : State) := exec (fp s) (.subImm 31 31 224)
private def first (s : State) := exec (locals s) (.ldr 11 29 2)
private def narrow (s : State) := exec (first s) (.ubfm 17 11 0 7)
private def second (s : State) := exec (narrow s) (.ldr 11 29 3)

private theorem same (s t : State) (a : Word) (h : s.mem = t.mem) :
    readMem s a = readMem t a := by
  simp only [readMem,readByte,h]

private theorem cancel (p x y : Word) : p + x - (p + y) = x - y := by
  have h : p + x = (x - y) + (p + y) := by
    rw [BitVec.add_comm p y, ← BitVec.add_assoc, BitVec.sub_add_cancel, BitVec.add_comm]
  exact (congrArg (· - (p + y)) h).trans (BitVec.add_sub_cancel _ _)

private theorem apart (s : State) (p x y w : Word)
    (h : 8 ≤ (x-y).toNat) (k : 8 ≤ (y-x).toNat) :
    readMem (writeMem s (p+y) w) (p+x) = readMem s (p+x) :=
  readMem_writeMem_apart s (p+x) (p+y) w (by rw [cancel]; exact h) (by rw [cancel]; exact k)

private theorem intact (s : State) (p r l x : Word) (slot : x = 0 ∨ x = 8) :
    readMem (writeMem (writeMem s (p + pairOffset 126) r)
      (p + pairOffset 126 + 8) l) (p+x) = readMem s (p+x) := by
  have h : p + pairOffset 126 + 8 = p + (pairOffset 126 + 8) := BitVec.add_assoc _ _ _
  rw [h]
  have one := apart s p x (pairOffset 126) r (by rcases slot with rfl | rfl <;> decide)
    (by rcases slot with rfl | rfl <;> decide)
  exact (apart (writeMem s (p + pairOffset 126) r) p x (pairOffset 126+8) l
    (by rcases slot with rfl | rfl <;> decide)
    (by rcases slot with rfl | rfl <;> decide)).trans one

private theorem untouched (s t : State) (x : Word) (slot : x = 0 ∨ x = 8)
    (mem : t.mem = (pushFrame s).mem) :
    readMem t (s.sp+x) = readMem s (s.sp+x) := by
  let u := writeMem (writeMem s (s.sp + pairOffset 126) (s.regs 29))
    (s.sp + pairOffset 126 + 8) (s.regs 30)
  have e : t.mem = u.mem := by
    rw [mem]
    simp only [pushFrame,exec,readReg,readRegSP,writeRegSP,writeMem,nextPc,u,
      show ((31 : Fin 32).val == 31) = true from rfl,
      show ((29 : Fin 32).val == 31) = false from rfl,
      show ((30 : Fin 32).val == 31) = false from rfl,
      show ((3 : Fin 4).val == 1) = false from rfl,
      show ((3 : Fin 4).val == 2) = false from rfl,
      Bool.false_eq_true, if_false, if_true]
  exact (same t u (s.sp+x) e).trans (intact s s.sp (s.regs 29) (s.regs 30) x slot)

private theorem load (s : State) (k : Nat) :
    (exec s (.ldr 11 29 k)).regs 11 =
      readMem s (s.regs 29 + BitVec.ofNat 64 (k*8)) := rfl

private theorem frame (s : State) : (locals s).regs 29 + 16 = s.sp := by
  change s.sp + pairOffset 126 + 0#64 + 16 = s.sp
  rw [show pairOffset 126 = -16 by decide, BitVec.add_zero, ← BitVec.sub_eq_add_neg,
      BitVec.sub_add_cancel]

private theorem localMem (s : State) : (locals s).mem = (pushFrame s).mem := by
  have reserve (t : State) : (exec t (.subImm 31 31 224)).mem = t.mem := rfl
  have setup (t : State) : (exec t (.addImm 29 31 0)).mem = t.mem := rfl
  exact (reserve (fp s)).trans (setup (pushFrame s))

private theorem narrowMem (s : State) : (narrow s).mem = (pushFrame s).mem := by
  have fetch (t : State) : (exec t (.ldr 11 29 2)).mem = t.mem := rfl
  have mask (t : State) : (exec t (.ubfm 17 11 0 7)).mem = t.mem := rfl
  exact (mask (first s)).trans ((fetch (locals s)).trans (localMem s))

private theorem narrowFP (s : State) : (narrow s).regs 29 = (locals s).regs 29 := by
  have fetch (t : State) : (exec t (.ldr 11 29 2)).regs 29 = t.regs 29 := rfl
  have mask (t : State) : (exec t (.ubfm 17 11 0 7)).regs 29 = t.regs 29 := rfl
  exact (mask (first s)).trans (fetch (locals s))

private theorem values (s : State) :
    (first s).regs 11 = readMem s s.sp ∧
    (second s).regs 11 = readMem s (s.sp+8) := by
  have at₁ : (locals s).regs 29 + BitVec.ofNat 64 (2*8) = s.sp + 0#64 :=
    (frame s).trans (BitVec.add_zero _).symm
  have at₂ : (narrow s).regs 29 + BitVec.ofNat 64 (3*8) = s.sp + 8 :=
    (congrArg (· + BitVec.ofNat 64 (3*8)) (narrowFP s)).trans
      ((BitVec.add_assoc ((locals s).regs 29) 16 8).symm.trans (congrArg (· + 8) (frame s)))
  constructor
  · exact (load (locals s) 2).trans ((congrArg (readMem (locals s)) at₁).trans
      ((untouched s (locals s) 0 (.inl rfl) (localMem s)).trans
        (congrArg (readMem s) (BitVec.add_zero _))))
  · exact (load (narrow s) 3).trans ((congrArg (readMem (narrow s)) at₂).trans
      (untouched s (narrow s) 8 (.inr rfl) (narrowMem s)))

private theorem kept (s : State) :
    (second s).regs 17 = bitfield false ((first s).regs 11) 0 7 := by
  have a (t : State) : (exec t (.ldr 11 29 3)).regs 17 = t.regs 17 := rfl
  have b (t : State) : (exec t (.ubfm 17 11 0 7)).regs 17 = bitfield false (t.regs 11) 0 7 := rfl
  exact (a (narrow s)).trans (b (first s))

private theorem advance {s t : State} (n : Nat) (h : step s = some t) :
    run (n+1) s = run n t := by
  rw [run,h]
  rfl

private theorem fetched (s : State)
    (aligned : s.sp.toNat % 16 = 0)
    (a : s.code s.pc.toNat = some 0xa9bf7bfd)
    (b : s.code (s.pc+4).toNat = some 0x910003fd)
    (c : s.code (s.pc+4+4).toNat = some 0xd10383ff)
    (d : s.code (s.pc+4+4+4).toNat = some 0xf9400bab)
    (e : s.code (s.pc+4+4+4+4).toNat = some 0xd3401d71)
    (f : s.code (s.pc+4+4+4+4+4).toNat = some 0xf9400fab) :
    run 4 s = some (first s) ∧ run 6 s = some (second s) := by
  have h₁ : step s = some (pushFrame s) :=
    step_of_decode a (by decide : decode 0xa9bf7bfd = some (.stp 29 30 31 3 126))
      (by simp [spFault,baseOf,aligned])
  have h₂ : step (pushFrame s) = some (fp s) :=
    step_of_decode (s := pushFrame s) b (by decide : decode 0x910003fd = some (.addImm 29 31 0)) rfl
  have h₃ : step (fp s) = some (locals s) :=
    step_of_decode (s := fp s) c (by decide : decode 0xd10383ff = some (.subImm 31 31 224)) rfl
  have h₄ : step (locals s) = some (first s) :=
    step_of_decode (s := locals s) d (by decide : decode 0xf9400bab = some (.ldr 11 29 2)) rfl
  have h₅ : step (first s) = some (narrow s) :=
    step_of_decode (s := first s) e (by decide : decode 0xd3401d71 = some (.ubfm 17 11 0 7)) rfl
  have h₆ : step (narrow s) = some (second s) :=
    step_of_decode (s := narrow s) f (by decide : decode 0xf9400fab = some (.ldr 11 29 3)) rfl
  constructor
  · rw [advance 3 h₁,advance 2 h₂,advance 1 h₃,advance 0 h₄]; rfl
  · rw [advance 5 h₁,advance 4 h₂,advance 3 h₃,advance 2 h₄,advance 1 h₅,advance 0 h₆]; rfl
/-- Start at the taken B.GE target of the successful stack guard. The exact bytes must
be present as fetched words. No condition on the incoming memory or registers
other than SP alignment is needed. -/
private theorem afterGuard (s : State)
    (aligned : s.sp.toNat % 16 = 0)
    (a : s.code s.pc.toNat = some 0xa9bf7bfd)
    (b : s.code (s.pc+4).toNat = some 0x910003fd)
    (c : s.code (s.pc+4+4).toNat = some 0xd10383ff)
    (d : s.code (s.pc+4+4+4).toNat = some 0xf9400bab)
    (e : s.code (s.pc+4+4+4+4).toNat = some 0xd3401d71)
    (f : s.code (s.pc+4+4+4+4+4).toNat = some 0xf9400fab) :
    ∃ u v, run 4 s = some u ∧ run 6 s = some v ∧
      u.regs 29 + 16 = s.sp ∧ v.regs 29 + 16 = s.sp ∧
      u.regs 11 = readMem s s.sp ∧ v.regs 11 = readMem s (s.sp+8) ∧
      v.regs 17 = bitfield false (readMem s s.sp) 0 7 := by
  obtain ⟨h₄,h₆⟩ := fetched s aligned a b c d e f
  have f₁ (t : State) : (exec t (.ldr 11 29 2)).regs 29 = t.regs 29 := rfl
  have f₂ (t : State) : (exec t (.ldr 11 29 3)).regs 29 = t.regs 29 := rfl
  exact ⟨first s,second s,h₄,h₆,(congrArg (· + 16) (f₁ (locals s))).trans (frame s),
    (congrArg (· + 16) ((f₂ (narrow s)).trans (narrowFP s))).trans (frame s),
    (values s).1, (values s).2,
    (kept s).trans (by rw [(values s).1])⟩

def guardWords : List (BitVec 32) := [0xd103c3e9, 0xeb1c013f, 0x5400004a]
def body : List (BitVec 32) :=
  [0xa9bf7bfd, 0x910003fd, 0xd10383ff, 0xf9400bab, 0xd3401d71, 0xf9400fab]

/-- The third instruction either skips the overflow branch or stops
just before it. No assumption about the overflow handler is needed. -/
theorem guardPC (s : State) (code : loaded s.code s.pc guardWords)
    (stack : s.sp.toNat < 2^63) (limit : (s.regs 28).toNat < 2^63) :
    ∃ t, run 3 s = some t ∧
      t.pc = (if (s.regs 28).toNat + 240 ≤ s.sp.toNat then s.pc+16 else s.pc+12) ∧
      t.sp = s.sp ∧ t.mem = s.mem ∧ t.code = s.code := by
  let r := exec s (.subImm 9 31 240)
  have pair : s.code s.pc.toNat = some 0xd103c3e9 ∧
      loaded r.code r.pc Darwin.StackGuard.words := code
  have h : step s = some r :=
    step_of_decode pair.1 (by decide : decode 0xd103c3e9 = some (.subImm 9 31 240)) rfl
  obtain ⟨t,done,pc,_,sp,mem,bytes⟩ :=
    Darwin.StackGuard.frame_branch_mod (s := r) (size := 240) pair.2 rfl (by decide) stack limit
  refine ⟨t,(advance 2 h).trans done,?_,sp,mem,bytes⟩
  change t.pc = (if (s.regs 28).toNat + 240 ≤ s.sp.toNat then
    s.pc+4+12 else s.pc+4+8) at pc
  rw [pc,BitVec.add_assoc,BitVec.add_assoc]
  rfl

/-- For low-half addresses, the guard passes at 240 bytes of headroom.
This is a comparison threshold. The theorem does not bound the stack footprint.
The loaded body starts at PC+16, after the overflow branch. -/
theorem guardedSlots (s : State) (code : loaded s.code s.pc guardWords)
    (after : loaded s.code (s.pc+16) body)
    (aligned : s.sp.toNat % 16 = 0)
    (stack : s.sp.toNat < 2^63) (limit : (s.regs 28).toNat < 2^63)
    (fits : (s.regs 28).toNat + 240 ≤ s.sp.toNat) :
    ∃ u v, run 7 s = some u ∧ run 9 s = some v ∧
      u.regs 29 + 16 = s.sp ∧ v.regs 29 + 16 = s.sp ∧
      u.regs 11 = readMem s s.sp ∧ v.regs 11 = readMem s (s.sp+8) ∧
      v.regs 17 = bitfield false (readMem s s.sp) 0 7 := by
  obtain ⟨t,h,pc,sp,mem,bytes⟩ := guardPC s code stack limit
  rw [if_pos fits] at pc
  have entry : loaded t.code t.pc body := by rw [pc,bytes]; exact after
  simp only [body,loaded] at entry
  obtain ⟨a,b,c,d,e,f,_⟩ := entry
  obtain ⟨u,v,p,q,w⟩ := afterGuard t (by rw [sp]; exact aligned) a b c d e f
  refine ⟨u,v,run_join h p,run_join h q,?_⟩
  simp only [sp,same t s _ mem] at w
  exact w

private def observedPC (sp limit : Word) : Option Word :=
  let s : State := {
    pc := 0
    sp := sp
    regs := fun i => if i == 28 then limit else 0
    code := fun n => if n % 4 == 0 then guardWords[n / 4]? else none
    mem := fun _ => none }
  (run 3 s).map State.pc

theorem guardBoundary :
    observedPC 0x1000 0xf10 = some 16 ∧
    observedPC 0x1000 0xf11 = some 12 ∧
    observedPC 0xe0 0 = some 12 ∧
    -- The wrapped comparison has N = 0 and V = 1. Signed GE is false.
    observedPC 0xe0 0x7fffffffffffffff = some 12 := by decide +kernel

/-- Distinguish the two loads even when the sum of the words would not.
The unused overflow instruction is deliberately absent. -/
private def sample (loads : List (BitVec 32)) : State :=
  let s : State := {
    pc := 0
    sp := 0x1000
    regs := fun i => if i == 28 then 0xf10 else 0
    code := fun n =>
      if n % 4 != 0 then none
      else if n < 16 then guardWords[n / 4]?
      else loads[(n - 16) / 4]?
    mem := fun _ => none }
  writeMem (writeMem s s.sp 19) (s.sp + 8) 23

private def observed (loads : List (BitVec 32)) : Option (Word × Word) := do
  let u ← run 7 (sample loads)
  let v ← run 9 (sample loads)
  return (u.regs 11, v.regs 11)

theorem order :
    observed body = some (19, 23) ∧
    observed ((body.set 3 0xf9400fab).set 5 0xf9400bab) = some (23, 19) := by
  decide +kernel

end Darwin.StackArguments
