-- SPDX-License-Identifier: Apache-2.0
import Darwin.FixtureCalls
open A64 Darwin.Stream Darwin.StartupSearch Darwin.Selected Darwin.Call
namespace Darwin.TinyReturn

/-! One small Darwin executable. The first two host calls use scripted
replies. At the arithmetic block we check the words and the frame,
then derive the argument to exit without testing the answer. -/

def tailWords : List (BitVec 32) :=
  [0xd3401c00,0x910003bf,0xa8c17bfd,0xd65f03c0]

/-- A pair of immediate loads with an exact byte-sized sum. -/
structure Operands where
  x : Nat
  y : Nat
  left : BitVec 32
  right : BitVec 32
  first : decode left = some (.movZ 0 x 0)
  second : decode right = some (.movZ 1 y 0)
  fits : x + y < 256

def fixture : Operands := ⟨2,1,0xd2800040,0xd2800021,by decide,by decide,by decide⟩

def Operands.words (p : Operands) : List (BitVec 32) :=
  p.left :: p.right :: 0x8b010000 :: tailWords

def block := fixture.words

theorem returnByte (s : State) (h : loaded s.code s.pc tailWords)
    (aligned : (s.regs 29).toNat % 16 = 0) :
    ∃ t, run 4 s = some t ∧ t.pc = readMem s (s.regs 29 + 8) ∧
      t.regs 0 = ((s.regs 0).extractLsb' 0 8).zeroExtend 64 ∧ t.sp = s.regs 29 + 16 ∧ t.regs 27 = s.regs 27 ∧
      t.mem = s.mem ∧ t.code = s.code := by
  simp only [tailWords,loaded] at h
  obtain ⟨hd,he,hf,hg,_⟩ := h
  have dd : decode 0xd3401c00#32 = some (.ubfm 0 0 0 7) := by decide
  have de : decode 0x910003bf#32 = some (.addImm 31 29 0) := by decide
  have df : decode 0xa8c17bfd#32 = some (.ldp 29 30 31 1 2) := by decide
  have dg : decode 0xd65f03c0#32 = some (.ret 30) := by decide
  let d := exec s (.ubfm 0 0 0 7)
  let e := exec d (.addImm 31 29 0)
  let f := exec e (.ldp 29 30 31 1 2)
  have sp : e.sp = s.regs 29 := by
    change s.regs 29 + 0 = _
    simp
  have safe : spFault e (.ldp 29 30 31 1 2) = false := by
    simp [spFault,baseOf,sp,aligned]
  rw [run_of_decode 3 hd dd rfl, run_of_decode (s := d) 2 he de rfl,
    run_of_decode (s := e) 1 hf df safe, run_of_decode (s := f) 0 hg dg rfl]
  refine ⟨exec f (.ret 30),rfl,?_,Darwin.Exit.low_byte _,?_,rfl,rfl,rfl⟩
  · change readMem e (e.sp + 8) = _
    rw [sp]
    rfl
  · change e.sp + 16 = _
    rw [sp]

theorem finish (s : State) (h : loaded s.code s.pc tailWords)
    (aligned : (s.regs 29).toNat % 16 = 0) (sum : s.regs 0 = 3) :
    ∃ t, run 4 s = some t ∧ t.pc = readMem s (s.regs 29 + 8) ∧
      t.regs 0 = 3 ∧ t.sp = s.regs 29 + 16 ∧ t.regs 27 = s.regs 27 ∧
      t.mem = s.mem ∧ t.code = s.code := by
  have proof := returnByte s h aligned
  simp only [sum] at proof
  exact proof

/-- The last five words compute the low byte of the sum, even when ADD wraps.
    No assumption about the two operands comes from the fixture. -/
theorem addReturn (s : State) (h : loaded s.code s.pc (0x8b010000 :: tailWords))
    (aligned : (s.regs 29).toNat % 16 = 0) :
    ∃ t, run 5 s = some t ∧ t.pc = readMem s (s.regs 29 + 8) ∧
      t.regs 0 = ((s.regs 0 + s.regs 1).extractLsb' 0 8).zeroExtend 64 ∧
      t.sp = s.regs 29 + 16 ∧ t.regs 27 = s.regs 27 ∧ t.mem = s.mem ∧ t.code = s.code := by
  obtain ⟨word,rest⟩ := h
  have decoded : decode 0x8b010000#32 = some (.addReg 0 0 1 0) := by decide
  let u := exec s (.addReg 0 0 1 0)
  have result : u.regs 0 = s.regs 0 + s.regs 1 := by
    change s.regs 0 + (s.regs 1 <<< 0) = _
    simp
  rw [run_of_decode 4 word decoded rfl]
  have proof := returnByte u rest aligned
  simp only [result] at proof
  exact proof

/-- Two immediate loads, ADD, byte mask and frame return. -/
theorem Operands.returns (p : Operands) (s : State) (h : loaded s.code s.pc p.words)
    (aligned : (s.regs 29).toNat % 16 = 0) :
    ∃ t, run 7 s = some t ∧ t.pc = readMem s (s.regs 29 + 8) ∧
      t.regs 0 = BitVec.ofNat 64 (p.x + p.y) ∧ t.sp = s.regs 29 + 16 ∧ t.regs 27 = s.regs 27 ∧
      t.mem = s.mem ∧ t.code = s.code := by
  unfold Operands.words at h
  obtain ⟨ha,hb,rest⟩ := h
  let a := exec s (.movZ 0 p.x 0)
  let b := exec a (.movZ 1 p.y 0)
  rw [run_of_decode 6 ha p.first rfl, run_of_decode (s := a) 5 hb p.second rfl]
  have result : ((b.regs 0 + b.regs 1).extractLsb' 0 8).zeroExtend 64 =
      BitVec.ofNat 64 (p.x + p.y) := by
    apply BitVec.eq_of_toNat_eq
    change (((BitVec.ofNat 64 (p.x &&& 65535) <<< 0 +
      (BitVec.ofNat 64 (p.y &&& 65535) <<< 0)).extractLsb' 0 8).zeroExtend 64).toNat = _
    rw [show 65535 = 2^16-1 from rfl,Nat.and_two_pow_sub_one_eq_mod,Nat.and_two_pow_sub_one_eq_mod]
    have := p.fits
    simp [BitVec.toNat_add]
    omega
  have proof := addReturn b rest aligned
  rw [result] at proof
  exact proof

theorem returns (s : State) (h : loaded s.code s.pc block)
    (aligned : (s.regs 29).toNat % 16 = 0) :
    ∃ t, run 7 s = some t ∧ t.pc = readMem s (s.regs 29 + 8) ∧
      t.regs 0 = 3 ∧ t.sp = s.regs 29 + 16 ∧ t.regs 27 = s.regs 27 ∧
      t.mem = s.mem ∧ t.code = s.code := by
  exact fixture.returns s h aligned

open Darwin.FixtureImports Darwin.Selected.Commands Darwin.EntryLayout

/-- The small image has a 64 KiB text segment. Restrict all modeled fetches,
    including those after a host reply, to the corresponding code window. -/
def initial (b : ByteArray) : State :=
  { start b with code := fun a =>
      if a + 4 ≤ base + 0x10000 then (start b).code a else none }

def shape (b : ByteArray) : Bool :=
  decide (offset b = 0xc038 ∧ field b 12 4 = 2 ∧ field b 16 4 = positions.length ∧
    field b 20 4 = 0x2f8 ∧ field b 0x80 8 = base ∧ field b 0x88 8 = 0x10000 ∧
    field b 0x90 8 = 0 ∧ field b 0x98 8 = 0x10000 ∧ field b 0xa4 4 = 5 ∧
    dataOff b = 0x10000 ∧ field b 0x118 8 = base + 0x10000 ∧
    field b 0x168 8 = base + 0x10000 ∧ field b 0x178 4 = 0x10000 ∧
    fix b = 0x18000 ∧ stop b ≤ b.size) &&
  follows b 0x318 32 positions && segmentsFit b && noUnixThread b &&
  positions.map (fun p => field b p 4) ==
    [25,25,25,25,0x80000034,0x80000033,2,11,14,27,50,0x80000028,12,29] &&
  decide (field b 0x2d8 4 = 24 ∧ field b 0x1ec 4 = 1728) &&
  mainCommands b == [0x2b8] && textCommands b == [0x68] &&
  matchesBytes b 0x2e8 "/usr/lib/libSystem.B.dylib" &&
  chainOK b && binds b 0 exitTarget "_exit" &&
  binds b 6 0x8010000000000006 "_mmap" && binds b 94 0x801000000000005e "_signal"

open Darwin.Write Darwin.Exit Darwin.FixtureCalls

def slot : Reloc := ⟨0xd2800010,0xf2a00030,0,1,0x10000,by decide,by decide,by decide⟩

def Operands.acceptsTail (p : Operands) (b : ByteArray) (s : State) : Bool :=
  ((List.range 8).all fun i => s.mem (base + 0x10000 + i) == (init b).mem (base + 0x10000 + i)) &&
  prefixMatches s.code s.pc p.words &&
  prefixMatches s.code (readMem s (s.regs 29 + 8)) (callWords slot) &&
  decide (s.pc = 0x10000c01c ∧ readMem s (s.regs 29 + 8) = 0x10000c268 ∧
    s.regs 27 = 0x100000000 ∧ (s.regs 29).toNat % 16 = 0 ∧ readMem s (s.regs 27 + slot.offset) = exitTarget)

theorem Operands.toExit (p : Operands) {b : ByteArray} (s : State) (pass : p.acceptsTail b s = true) :
    ∃ t, run 12 s = some t ∧ t.pc = exitTarget ∧ t.regs 0 = BitVec.ofNat 64 (p.x + p.y) ∧
      ∀ status, service ((t.regs 0).extractLsb' 0 32) (.normal status) → status = BitVec.ofNat 8 (p.x + p.y) := by
  simp only [Operands.acceptsTail,Bool.and_eq_true,decide_eq_true_eq] at pass
  obtain ⟨⟨⟨_,words⟩,stub⟩,_,_,_,align,bind⟩ := pass
  obtain ⟨u,ret,pc,value,_,baseReg,mem,code⟩ := p.returns s (matches_loaded _ _ _ words) align
  have tail : loaded u.code u.pc (callWords slot) := by
    rw [code,pc]
    exact matches_loaded _ _ _ stub
  have dest := call_pc (p := slot) u
  rw [baseReg] at dest
  have target : (called slot u).pc = exitTarget := by
    rw [dest]
    simpa only [readMem,readByte,mem] using bind
  refine ⟨called slot u,run_join ret (execute_call u tail),target,value,?_⟩
  intro status
  change service ((u.regs 0).extractLsb' 0 32) (.normal status) → _
  rw [value]
  intro h
  change status = ((BitVec.ofNat 64 (p.x + p.y)).extractLsb' 0 32).extractLsb' 0 8 at h
  rw [h]
  apply BitVec.eq_of_toNat_eq
  simp

def Operands.reachBody (p : Operands) (b : ByteArray) : Option State := do
  guard (header b && checkPrefix b && shape b)
  let m ← via b 6 0x8010000000000006 71 (initial b)
  guard (accepts m (.mapping 44 0x220000000))
  let sig ← via b 94 0x801000000000005e 70 (reply m 0x220000000)
  guard (accepts sig .signal)
  let s ← run 14 (reply sig 0)
  guard (p.acceptsTail b s)
  return s

/-- From the selected entry to the modeled exit call. The last implication
    assumes normal completion, leaving interruption and divergence open. -/
theorem Operands.linked (p : Operands) {b : ByteArray} {s : State} (pass : p.reachBody b = some s) :
    header b = true ∧ checkPrefix b = true ∧ shape b = true ∧
    ∃ m sig t, Via b 6 0x8010000000000006 71 (initial b) m ∧ accepts m (.mapping 44 0x220000000) = true ∧
      Via b 94 0x801000000000005e 70 (reply m 0x220000000) sig ∧ accepts sig .signal = true ∧
      run 14 (reply sig 0) = some s ∧ run 12 s = some t ∧ t.pc = exitTarget ∧
      t.regs 0 = BitVec.ofNat 64 (p.x + p.y) ∧ ∀ status, service ((t.regs 0).extractLsb' 0 32) (.normal status) → status = BitVec.ofNat 8 (p.x + p.y) := by
  simp [Operands.reachBody,guard,Option.bind_eq_some_iff] at pass
  obtain ⟨⟨hd,pre,layout⟩,m,r1,a1,sig,r2,a2,r3,ok⟩ := pass
  obtain ⟨t,result⟩ := p.toExit s ok
  exact ⟨hd,pre,layout,m,sig,t,via_sound r1,a1,via_sound r2,a2,r3,result⟩

/-- Read both words from the image and require the claimed operands in order.
    A matching total alone does not establish the two separate loads. -/
def operands? (b : ByteArray) (x y : Nat) : Option Operands :=
  let l := BitVec.ofNat 32 (field b 0xc01c 4)
  let r := BitVec.ofNat 32 (field b 0xc020 4)
  if h : decode l = some (.movZ 0 x 0) ∧ decode r = some (.movZ 1 y 0) ∧ x + y < 256 then
    some ⟨x,y,l,r,h.1,h.2.1,h.2.2⟩
  else none

def reachSum (b : ByteArray) (x y : Nat) : Option State :=
  (operands? b x y).bind fun p => p.reachBody b

/-- One image cannot be accepted for two different ordered operand pairs,
    including pairs with the same sum. -/
theorem uniqueOperands {b : ByteArray} {x y x' y' : Nat} {s t : State}
    (one : reachSum b x y = some s) (two : reachSum b x' y' = some t) :
    x = x' ∧ y = y' := by
  dsimp only [reachSum, operands?] at one two
  split at one
  · rename_i h
    split at two
    · rename_i k
      have first := h.1.symm.trans k.1
      have second := h.2.1.symm.trans k.2.1
      simp only [Option.some.injEq, Instr.movZ.injEq, true_and, and_true] at first second
      exact ⟨first,second⟩
    · cases two
  · cases one

/-- For the selected entry and fixed host replies, both the exit argument
    and any normal status equal the natural sum. The range check excludes
    truncation. No assertion is made about source-level overflow. -/
theorem linkedSum {x y : Nat} {b : ByteArray} {s : State} (pass : reachSum b x y = some s) :
    x + y < 256 ∧ header b = true ∧ checkPrefix b = true ∧ shape b = true ∧
    ∃ m sig t, Via b 6 0x8010000000000006 71 (initial b) m ∧ accepts m (.mapping 44 0x220000000) = true ∧
      Via b 94 0x801000000000005e 70 (reply m 0x220000000) sig ∧ accepts sig .signal = true ∧
      run 14 (reply sig 0) = some s ∧ run 12 s = some t ∧ t.pc = exitTarget ∧
      (t.regs 0).toNat = x + y ∧ ∀ status, service ((t.regs 0).extractLsb' 0 32) (.normal status) → status.toNat = x + y := by
  dsimp only [reachSum, operands?] at pass
  split at pass
  · rename_i h
    obtain ⟨hd,pre,layout,m,sig,t,r1,a1,r2,a2,r3,r4,pc,result,normal⟩ :=
      (Operands.mk x y _ _ h.1 h.2.1 h.2.2).linked pass
    refine ⟨h.2.2,hd,pre,layout,m,sig,t,r1,a1,r2,a2,r3,r4,pc,?_,?_⟩
    · rw [result]
      exact Nat.mod_eq_of_lt (by have := h.2.2; change x + y < 2^64; omega)
    · intro status ok
      rw [normal status ok]
      exact Nat.mod_eq_of_lt h.2.2
  · cases pass

/-- Keep the original two-plus-one probe at exactly its original scope. -/
def acceptsTail := fixture.acceptsTail

theorem toExit {b : ByteArray} (s : State) (pass : acceptsTail b s = true) :
    ∃ t, run 12 s = some t ∧ t.pc = exitTarget ∧ t.regs 0 = 3 ∧
      ∀ status, service ((t.regs 0).extractLsb' 0 32) (.normal status) → status = 3 := by
  exact fixture.toExit s pass

def reachBody := fixture.reachBody

theorem linked {b : ByteArray} {s : State} (pass : reachBody b = some s) :
    header b = true ∧ checkPrefix b = true ∧ shape b = true ∧
    ∃ m sig t, Via b 6 0x8010000000000006 71 (initial b) m ∧ accepts m (.mapping 44 0x220000000) = true ∧
      Via b 94 0x801000000000005e 70 (reply m 0x220000000) sig ∧ accepts sig .signal = true ∧
      run 14 (reply sig 0) = some s ∧ run 12 s = some t ∧ t.pc = exitTarget ∧
      t.regs 0 = 3 ∧ ∀ status, service ((t.regs 0).extractLsb' 0 32) (.normal status) → status = 3 := by
  exact fixture.linked pass

end Darwin.TinyReturn
