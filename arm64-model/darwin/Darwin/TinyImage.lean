-- SPDX-License-Identifier: Apache-2.0
import Darwin.TinyReturn

/-! Two measured layouts of the tiny ARM64 Darwin program. The command
    sizes choose a candidate. The walk, sections, fixups and actual calls
    must agree with it. There is no fallback to another layout. -/
namespace Darwin.TinyImage
open A64 Darwin.EntryLayout Darwin.Stream Darwin.StartupSearch Darwin.Call Darwin.Exit
open Darwin.TinyReturn (Operands operands?)
open Darwin.Selected.Commands (follows follows_sound Walk)
open Darwin.FixtureCalls (viaAt ViaAt viaAt_sound)
open Darwin.FixtureImports (matchesBytes)

inductive Layout where
  | textOnly
  | withConst
  deriving DecidableEq, Repr

namespace Layout

def textSections : Layout → Nat | .textOnly => 1 | .withConst => 2
def dataSections : Layout → Nat | .textOnly => 1 | .withConst => 3
def importCount : Layout → Nat | .textOnly => 112 | .withConst => 123
def fixBytes : Layout → Nat | .textOnly => 1728 | .withConst => 1888

-- A segment command has a 72-byte header and 80 bytes per section.
def dataCmd (l : Layout) := 0x68 + 72 + 80*l.textSections
def linkCmd (l : Layout) := l.dataCmd + 72 + 80*l.dataSections
def mainCmd (l : Layout) := l.linkCmd + 0x120
def endCmd (l : Layout) := l.mainCmd + 96
def positions (l : Layout) :=
  [32,0x68,l.dataCmd,l.linkCmd] ++
    [72,88,104,128,208,240,264,288,312,368].map (l.linkCmd + ·)

def commands (l : Layout) (b : ByteArray) : Bool :=
  follows b l.endCmd 32 l.positions &&
  decide (field b 0 4 = 0xfeedfacf ∧ field b 4 4 = 0x100000c ∧ field b 12 4 = 2 ∧
    field b 16 4 = l.positions.length ∧ field b 20 4 + 32 = l.endCmd ∧
    field b 0xa8 4 = l.textSections ∧ field b (l.dataCmd+64) 4 = l.dataSections ∧
    field b (l.mainCmd+4) 4 = 24 ∧ field b (l.mainCmd+8) 8 = 0xc038 ∧
    field b (l.mainCmd+32) 4 = 24) &&
  l.positions.map (fun p => field b p 4) ==
    [25,25,25,25,0x80000034,0x80000033,2,11,14,27,50,0x80000028,12,29] &&
  matchesBytes b (l.mainCmd+48) "/usr/lib/libSystem.B.dylib"

theorem walked {l : Layout} {b : ByteArray} (ok : l.commands b = true) :
    Walk b l.endCmd 32 l.positions.length l.positions := by
  simp only [commands,Bool.and_eq_true] at ok
  exact follows_sound ok.1.1.1

/-- Check selected section fields in the two fixtures. The newer layout
    names a __bss section. The entry model handles memory separately. -/
def located (b : ByteArray) (a : Nat) (seg : String) (addr size off kind : Nat) : Bool :=
  matchesBytes b (a+16) seg &&
  decide (field b (a+32) 8 = base+addr ∧ field b (a+40) 8 = size ∧
          field b (a+48) 4 = off ∧ field b (a+64) 4 = kind)

def sections (l : Layout) (b : ByteArray) : Bool :=
  let text := l.dataCmd - 80
  let got := l.dataCmd + 72
  -- Account for all four segment names. In particular, the first command
  -- must not introduce a second __TEXT before the selected one.
  matchesBytes b 40 "__PAGEZERO" && matchesBytes b 0x70 "__TEXT" && matchesBytes b (l.dataCmd+8) "__DATA" &&
  matchesBytes b (l.linkCmd+8) "__LINKEDIT" &&
  (match l with
    | .textOnly => true
    | .withConst => matchesBytes b (0x68+72) "__const" &&
        matchesBytes b (got+80) "__data" && matchesBytes b (got+160) "__bss" &&
        located b (0x68+72) "__TEXT" 0x4000 0x8000 0x4000 0 &&
        located b (got+80) "__DATA" 0x14000 0x4000 0x14000 0 &&
        located b (got+160) "__DATA" 0x18000 0xc000 0 1) &&
  matchesBytes b text "__text" && matchesBytes b got "__got" &&
  decide (field b 0x80 8 = base ∧ field b 0x88 8 = 0x10000 ∧
    field b 0x90 8 = 0 ∧ field b 0x98 8 = 0x10000 ∧ field b 0xa4 4 = 5 ∧
    field b (l.dataCmd+56) 4 = 3 ∧ field b (l.dataCmd+60) 4 = 3 ∧
    field b (text+32) 8 = base + 0xc000 ∧ field b (text+40) 8 = 0x4000 ∧ field b (text+48) 4 = 0xc000 ∧
    field b (l.dataCmd+32) 8 = 0x14000 ∧ field b (l.dataCmd+24) 8 = base + 0x10000 ∧ field b (l.dataCmd+40) 8 = 0x10000 ∧
    field b (l.dataCmd+48) 8 = 0x8000 ∧ field b (got+32) 8 = base + 0x10000 ∧
    field b (got+40) 8 = 8*l.importCount ∧ field b (got+48) 4 = 0x10000 ∧
    field b (l.linkCmd+40) 8 = 0x18000 ∧ l.fixBytes ≤ field b (l.linkCmd+48) 8 ∧
    0x18000 + field b (l.linkCmd+48) 8 ≤ b.size)

def names (l : Layout) := 76 + 4*l.importCount

def chain (l : Layout) (b : ByteArray) : Bool :=
  let f := 0x18000
  decide (field b (l.linkCmd+80) 4 = f ∧ field b (l.linkCmd+84) 4 = l.fixBytes ∧
    f + l.fixBytes ≤ b.size ∧ field b (f+56) 2 = 16384 ∧ field b (f+58) 2 = 6 ∧
    field b (f+60) 8 = 0x10000 ∧ field b (f+68) 4 = 0 ∧
    field b (f+72) 2 = 1 ∧ field b (f+74) 2 = 0) &&
  (List.range l.importCount).all (fun i =>
    let tag := if i+1 == l.importCount then 0x8000000000000000 else 0x8010000000000000
    field b (0x10000+8*i) 8 == tag+i) &&
  [0,32,76,l.names,l.importCount,1,0].zipIdx.all (fun (x,i) => field b (f+4*i) 4 == x) &&
  [4,0,0,20,0,24].zipIdx.all (fun (x,i) => field b (f+32+4*i) 4 == x)

def slotAddr (i : Nat) := base + 0x10000 + 8*i

def binds (l : Layout) (b : ByteArray) (i : Nat) (pc : Word) (sym : String) : Bool :=
  let entry := field b (0x18000+76+4*i) 4
  let name := 0x18000 + l.names + entry / 512
  let a := slotAddr i
  decide (i < l.importCount ∧ entry % 512 = 1 ∧ name + sym.toUTF8.size < 0x18000 + l.fixBytes ∧
    field b (0x10000+8*i) 8 = pc.toNat) &&
  matchesBytes b name sym && present (init b) a 8 && load (init b) 3 (BitVec.ofNat 64 a) == pc

/-- A name in the chained imports and the slot read by the modeled call.
    This describes the image before any real loader has resolved the symbol. -/
def Bound (l : Layout) (b : ByteArray) (i : Nat) (pc : Word) (sym : String) : Prop :=
  let entry := field b (0x18000+76+4*i) 4
  let name := 0x18000 + l.names + entry / 512
  i < l.importCount ∧ entry % 512 = 1 ∧ name + sym.toUTF8.size < 0x18000 + l.fixBytes ∧
    field b (0x10000+8*i) 8 = pc.toNat ∧ matchesBytes b name sym = true ∧
    present (init b) (slotAddr i) 8 = true ∧ load (init b) 3 (BitVec.ofNat 64 (slotAddr i)) = pc

theorem bound {l : Layout} {b : ByteArray} {i : Nat} {pc : Word} {sym : String}
    (h : l.binds b i pc sym = true) : l.Bound b i pc sym := by
  simp only [binds,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] at h
  obtain ⟨⟨⟨⟨a,c,d,e⟩,f⟩,g⟩,j⟩ := h
  exact ⟨a,c,d,e,f,g,j⟩

def valid (l : Layout) (b : ByteArray) : Bool :=
  l.commands b && l.sections b && l.chain b && l.binds b 0 exitTarget "_exit" &&
  l.binds b 6 0x8010000000000006 "_mmap" && l.binds b 94 0x801000000000005e "_signal"

end Layout

def selectLayout (b : ByteArray) : Option Layout :=
  match field b 20 4 with
  | 760 => some .textOnly
  | 1000 => some .withConst
  | _ => none

-- Both layouts select the same entry offset. The initial state uses only
-- the text window that both section checks require.
def initial (b : ByteArray) : State :=
  { init b with pc := BitVec.ofNat 64 (base+0xc038), code := fun a =>
      if a + 4 ≤ base + 0x10000 then (init b).code a else none }

/-- In both layouts, virtual offset 0x18000 starts the zero-filled tail
    of __DATA. Only the newer layout names this region __bss.
    File offset 0x18000 starts __LINKEDIT, mapped at virtual offset 0x24000.
    Only the compatibility run of the older fixture retains flat memory. -/
def placement (l : Layout) (b : ByteArray) : Bool :=
  let p := l.linkCmd
  decide (field b (p+24) 8 = base+0x24000 ∧ field b (p+32) 8 = 0x4000 ∧
    field b (p+40) 8 = 0x18000 ∧ field b (p+48) 8 ≤ 0x4000 ∧
    0x18000 + field b (p+48) 8 = b.size)

def mappedMem (b : ByteArray) (prior : Nat → Option (BitVec 8)) (a : Nat) :=
  if base+0x18000 ≤ a ∧ a < base+0x24000 then some 0
  else if base+0x24000 ≤ a ∧ a < base+0x28000 then
    some ((b[0x18000+(a-(base+0x24000))]?).getD 0).toBitVec
  else prior a

def mappedEntry (b : ByteArray) : State :=
  { initial b with mem := mappedMem b (initial b).mem }

def entry (l : Layout) (b : ByteArray) : State :=
  match l with
  | .textOnly => initial b
  | .withConst => mappedEntry b

theorem outside (b : ByteArray) (prior : Nat → Option (BitVec 8)) (a : Nat)
    (h : a < base+0x18000 ∨ base+0x28000 ≤ a) : mappedMem b prior a = prior a := by
  unfold mappedMem
  rw [if_neg (by omega),if_neg (by omega)]

theorem bssZero (b : ByteArray) (prior : Nat → Option (BitVec 8)) (i : Nat) (h : i < 0xc000) :
    mappedMem b prior (base+0x18000+i) = some 0 := by
  unfold mappedMem
  rw [if_pos (by omega)]

theorem linkBytes (b : ByteArray) (prior : Nat → Option (BitVec 8)) (i : Nat) (h : i < 0x4000) :
    mappedMem b prior (base+0x24000+i) = some ((b[0x18000+i]?).getD 0).toBitVec := by
  unfold mappedMem
  rw [if_neg (by omega),if_pos (by omega),Nat.add_sub_cancel_left]

theorem importBytes (b : ByteArray) (prior : Nat → Option (BitVec 8))
    (i : Nat) (h : i < 123) (j : Nat) (k : j < 8) :
    mappedMem b prior (Layout.slotAddr i+j) = prior (Layout.slotAddr i+j) := by
  apply outside
  unfold Layout.slotAddr
  omega

def prefixOK (b : ByteArray) : Bool :=
  let x := BitVec.ofNat 32 (field b 0xc03c 4)
  let y := BitVec.ofNat 32 (field b 0xc040 4)
  prefixMatches (initial b).code (initial b).pc (Startup.words x y) &&
    decide (decode x = some (.movZ 9 0xc038 0) ∧ decode y = some (.movK 9 0 1))

def legacy (b : ByteArray) (l : Layout) : Bool :=
  match l with
  | .withConst => true
  | .textOnly => Darwin.Selected.header b && Darwin.Selected.checkPrefix b &&
      Darwin.TinyReturn.shape b && decide (Darwin.Selected.offset b = 0xc038 ∧
        Darwin.FixtureImports.dataOff b = 0x10000)

/-- Both views fix the entry from the image. Only the older layout
    distinguishes them. No caller-supplied register state is accepted. -/
inductive View where
  | compatibility
  | segments

def View.start (v : View) (l : Layout) (b : ByteArray) : State :=
  match v with
  | .compatibility => entry l b
  | .segments => mappedEntry b

def reachFrom (v : View) (l : Layout) (b : ByteArray) (x y : Nat) : Option State := do
  guard (selectLayout b = some l ∧ l.valid b = true ∧ prefixOK b = true ∧ placement l b = true ∧ legacy b l = true)
  let p ← operands? b x y
  let m ← viaAt b (Layout.slotAddr 6) 0x8010000000000006 71 (v.start l b)
  guard (accepts m (.mapping 44 0x220000000))
  let sig ← viaAt b (Layout.slotAddr 94) 0x801000000000005e 70 (reply m 0x220000000)
  guard (accepts sig .signal)
  let s ← run 14 (reply sig 0)
  guard (p.acceptsTail b s)
  return s

def reach (l : Layout) (b : ByteArray) := reachFrom .compatibility l b

def mapped (l : Layout) (b : ByteArray) := reachFrom .segments l b

theorem linked {v : View} {b : ByteArray} {x y : Nat} {l : Layout} {s : State}
    (pass : reachFrom v l b x y = some s) :
    selectLayout b = some l ∧ l.valid b = true ∧ prefixOK b = true ∧ placement l b = true ∧
    Walk b l.endCmd 32 l.positions.length l.positions ∧ x + y < 256 ∧
    l.Bound b 0 exitTarget "_exit" ∧ l.Bound b 6 0x8010000000000006 "_mmap" ∧
    l.Bound b 94 0x801000000000005e "_signal" ∧
    ∃ m sig t, ViaAt b (Layout.slotAddr 6) 0x8010000000000006 71 (v.start l b) m ∧
      accepts m (.mapping 44 0x220000000) = true ∧
      ViaAt b (Layout.slotAddr 94) 0x801000000000005e 70 (reply m 0x220000000) sig ∧
      accepts sig .signal = true ∧ run 14 (reply sig 0) = some s ∧
      run 12 s = some t ∧ t.pc = exitTarget ∧ (t.regs 0).toNat = x + y ∧
      ∀ status, service ((t.regs 0).extractLsb' 0 32) (.normal status) → status.toNat = x + y := by
  simp [reachFrom,guard,Option.bind_eq_some_iff] at pass
  obtain ⟨⟨sel,v,pre,pl,_⟩,p,pair,m,r1,a1,sig,r2,a2,r3,ok⟩ := pass
  have walk := v
  simp only [Layout.valid,Bool.and_eq_true] at walk
  obtain ⟨t,tail,pc,result,normal⟩ := p.toExit s ok
  dsimp only [operands?] at pair
  split at pair
  · rename_i h
    cases pair
    refine ⟨sel,v,pre,pl,Layout.walked walk.1.1.1.1.1,h.2.2,
      Layout.bound walk.1.1.2,Layout.bound walk.1.2,Layout.bound walk.2,m,sig,t,viaAt_sound r1,a1,
      viaAt_sound r2,a2,r3,tail,pc,?_,?_⟩
    · rw [result]
      exact Nat.mod_eq_of_lt (by have := h.2.2; change x+y < 2^64; omega)
    · intro status done
      rw [normal status done]
      exact Nat.mod_eq_of_lt h.2.2
  · cases pair

/-- On an accepted image the zero default can never substitute for a
    missing byte inside the declared file-backed part of __LINKEDIT. -/
theorem fileBacked {l : Layout} {b : ByteArray} {x y : Nat} {s : State}
    (pass : mapped l b x y = some s) (i : Nat)
    (h : i < field b (l.linkCmd+48) 8) :
    ∃ byte, b[0x18000+i]? = some byte ∧
      (mappedEntry b).mem (base+0x24000+i) = some byte.toBitVec := by
  have pl := (linked pass).2.2.2.1
  simp only [placement,decide_eq_true_eq] at pl
  obtain ⟨_,_,_,bound,size⟩ := pl
  have index : 0x18000+i < b.size := by omega
  have eq : b[0x18000+i]? = some b[0x18000+i] := getElem?_pos b _ index
  refine ⟨_,eq,?_⟩
  change mappedMem b (initial b).mem (base+0x24000+i) = _
  rw [linkBytes b _ i (by omega),eq]
  rfl

/-- Even without the header selector, both validations cannot succeed. -/
theorem uniqueLayout {b : ByteArray} {l k : Layout}
    (one : l.valid b = true) (two : k.valid b = true) : l = k := by
  have count : ∀ j : Layout, j.valid b = true → field b 0xa8 4 = j.textSections := by
    intro j h
    simp only [Layout.valid,Layout.commands,Bool.and_eq_true,decide_eq_true_eq] at h
    exact h.1.1.1.1.1.1.1.2.2.2.2.2.2.1
  have eq := (count l one).symm.trans (count k two)
  cases l <;> cases k <;> first | rfl | contradiction

/-- Recover the previous result, including its exact intermediate state. -/
theorem preserves {b : ByteArray} {x y : Nat} {s : State}
    (one : reach .textOnly b x y = some s) : Darwin.TinyReturn.reachSum b x y = some s := by
  simp [reach,reachFrom,View.start,guard,Option.bind_eq_some_iff] at one
  obtain ⟨⟨_,_,_,_,old⟩,p,pair,m,r1,a1,sig,r2,a2,r3,ok⟩ := one
  simp only [legacy,Bool.and_eq_true,decide_eq_true_eq] at old
  obtain ⟨⟨⟨hd,pr⟩,sh⟩,off,dat⟩ := old
  have initEq : Darwin.TinyReturn.initial b = initial b := by
    unfold Darwin.TinyReturn.initial Darwin.Selected.start initial
    rw [off]
  simp [Darwin.TinyReturn.reachSum, Darwin.TinyReturn.Operands.reachBody, pair, guard,
    hd,pr,sh,initEq, Darwin.FixtureCalls.via,Darwin.FixtureImports.address,dat,
    Option.bind_eq_some_iff]
  exact ⟨m,r1,a1,sig,r2,a2,r3,ok⟩

/-- The same observation cannot certify different loads with the same sum. -/
theorem uniqueInputs {b : ByteArray} {x y u v : Nat} {l k : Layout} {s t : State}
    (one : reach l b x y = some s) (two : reach k b u v = some t) :
    l = k ∧ x = u ∧ y = v := by
  refine ⟨uniqueLayout (linked one).2.1 (linked two).2.1,?_⟩
  simp [reach,reachFrom,View.start,guard,Option.bind_eq_some_iff] at one two
  obtain ⟨_,_,h,_⟩ := one
  obtain ⟨_,_,g,_⟩ := two
  dsimp only [operands?] at h g
  split at h
  · rename_i a
    split at g
    · rename_i d
      have first := a.1.symm.trans d.1
      have second := a.2.1.symm.trans d.2.1
      simp only [Option.some.injEq,Instr.movZ.injEq,true_and,and_true] at first second
      exact ⟨first,second⟩
    · cases g
  · cases h

/-- Compare the older flat and mapped executions at the observable exit.
    The intermediate states may differ in memory. Both runs must succeed. -/
theorem sameExit {b : ByteArray} {x y : Nat} {s t : State}
    (flat : reach .textOnly b x y = some s) (seg : mapped .textOnly b x y = some t) :
    Darwin.TinyReturn.reachSum b x y = some s ∧
    ∃ u v, run 12 s = some u ∧ run 12 t = some v ∧
      u.pc = exitTarget ∧ v.pc = exitTarget ∧ u.regs 0 = v.regs 0 ∧
      (v.regs 0).toNat = x+y := by
  obtain ⟨_,_,_,_,_,_,_,_,_,_,_,u,_,_,_,_,_,a,c,e,_⟩ := linked flat
  obtain ⟨_,_,_,_,_,_,_,_,_,_,_,v,_,_,_,_,_,d,f,g,_⟩ := linked seg
  exact ⟨preserves flat,u,v,a,d,c,f,BitVec.eq_of_toNat_eq (e.trans g.symm),g⟩

end Darwin.TinyImage
