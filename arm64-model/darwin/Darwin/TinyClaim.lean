-- SPDX-License-Identifier: Apache-2.0
import Darwin.TinyImage

/-! A probe for the canonical two-literal source below on Darwin ARM64.
The mapped model scripts the mapping and signal replies. We only describe
normal exit if reached. This does not implement Rattle source semantics,
validate a general Mach-O loader, or justify a compiler verdict. -/
open A64 Darwin.Stream Darwin.Exit Darwin.TinyImage
namespace Darwin.TinyClaim

/-- Read the answer from the modeled exit register before looking at the claim. -/
def observe (b : ByteArray) (x y : Nat) : Option Nat := do
  let l ← selectLayout b
  let s ← mapped l b x y
  let t ← run 12 s
  guard (t.pc = exitTarget)
  return (t.regs 0).toNat

theorem sound {b : ByteArray} {x y n : Nat} (ok : observe b x y = some n) :
    n = x + y ∧ n < 256 ∧
    ∃ l s t, selectLayout b = some l ∧ mapped l b x y = some s ∧
      run 12 s = some t ∧ t.pc = exitTarget ∧
      (∃ status, service ((t.regs 0).extractLsb' 0 32) (.normal status)) ∧
      ∀ status, service ((t.regs 0).extractLsb' 0 32) (.normal status) → status.toNat = n := by
  simp [observe, guard, Option.bind_eq_some_iff] at ok
  obtain ⟨l,sel,s,step,t,tail,pc,rfl⟩ := ok
  obtain ⟨_,_,_,_,_,fits,_,_,_,_,_,u,_,_,_,_,_,done,_,value,normal⟩ :=
    Darwin.TinyImage.linked step
  rw [tail] at done
  cases done
  refine ⟨value, value.symm ▸ fits, l,s,t,sel,step,tail,pc,⟨_,rfl⟩,?_⟩
  exact fun status h => (normal status h).trans value.symm

/-- One exact source grammar, including whitespace. The target is Darwin ARM64 only. -/
def source (x y n : Nat) : ByteArray :=
  ("#[total]\nfn main() -> u8 ensures { result ≡ " ++ toString n ++ " } { " ++
    toString x ++ " + " ++ toString y ++ " }\n").toUTF8

open Darwin.Selected Darwin.StartupSearch Darwin.Call Darwin.TinyReturn

def inputs (b : ByteArray) : Option (Nat × Nat) := do
  let .movZ 0 x 0 ← decode (BitVec.ofNat 32 (Darwin.EntryLayout.field b 0xc01c 4)) | none
  let .movZ 1 y 0 ← decode (BitVec.ofNat 32 (Darwin.EntryLayout.field b 0xc020 4)) | none
  return (x,y)

theorem recovered {b : ByteArray} {x y n : Nat} (ok : observe b x y = some n) :
    inputs b = some (x,y) := by
  obtain ⟨_,_,l,s,_,_,step,_⟩ := sound ok
  simp [mapped,reachFrom,guard,Option.bind_eq_some_iff] at step
  obtain ⟨_,_,h,_⟩ := step
  dsimp only [operands?] at h
  split at h
  · rename_i a
    simp [inputs,a.1,a.2.1]
  · cases h

/-- Derive the one accepted source from the image, without a supplied witness. -/
def expected (b : ByteArray) : Option ByteArray := do
  let (x,y) ← inputs b
  let n ← observe b x y
  return source x y n

theorem exactSource {src b : ByteArray} :
    expected b = some src ↔
    ∃ x y n, observe b x y = some n ∧ n = x+y ∧ src = source x y n := by
  constructor
  · intro ok
    cases eq : inputs b with
    | none => simp [expected,eq] at ok
    | some pair =>
      obtain ⟨x,y⟩ := pair
      cases obs : observe b x y with
      | none => simp [expected,eq,obs] at ok
      | some n =>
        simp [expected,eq,obs] at ok
        exact ⟨x,y,n,obs,(sound obs).1,ok.symm⟩
  · rintro ⟨x,y,n,obs,_,rfl⟩
    simp [expected,recovered obs,obs]

def acceptsSource (src b : ByteArray) : Bool := decide (expected b = some src)

theorem acceptsSource_iff {src b : ByteArray} :
    acceptsSource src b = true ↔
    ∃ x y n, observe b x y = some n ∧ n = x+y ∧ src = source x y n := by
  simp only [acceptsSource,decide_eq_true_eq,exactSource]

private theorem front (ds tail : List Char)
    (h : ∀ c ∈ ds, c.isDigit = true) :
    (ds ++ ' ' :: tail).takeWhile Char.isDigit = ds := by
  induction ds with
  | nil => rfl
  | cons a xs ih =>
    have ha := h a (by simp)
    have rest := ih (fun c hc => h c (by simp [hc]))
    simp [ha, rest]

private theorem separate {x y : Nat} {r s : List Char}
    (h : Nat.toDigits 10 x ++ ' ' :: r = Nat.toDigits 10 y ++ ' ' :: s) :
    x = y ∧ r = s := by
  have eq := congrArg (List.takeWhile Char.isDigit) h
  have digits (n : Nat) (c : Char) (hc : c ∈ Nat.toDigits 10 n) :=
    Nat.isDigit_of_mem_toDigits (by decide) (by decide) hc
  rw [front _ _ (digits x),front _ _ (digits y)] at eq
  have same := congrArg (fun l => Nat.ofDigitChars 10 l 0) eq
  simp only [Nat.ofDigitChars_ten_toDigits] at same
  rw [eq] at h
  exact ⟨same,(List.cons.inj (List.append_cancel_left h)).2⟩

private theorem utf {a b : String} (h : a.toUTF8 = b.toUTF8) : a = b := by
  cases a
  cases b
  cases h
  rfl

/-- Equality of the rendered UTF-8 fixes all three literals. Each decimal
    field ends at a space, even when its width changes. -/
theorem source_injective {x y n a c m : Nat} (h : source x y n = source a c m) :
    x = a ∧ y = c ∧ n = m := by
  unfold source at h
  have same := congrArg String.toList (utf h)
  simp only [String.toList_append,Nat.toString_eq_ofList_toDigits,String.toList_ofList,
    List.append_assoc] at same
  have e := List.append_cancel_left same
  have sepN : " } { ".toList = [' ', '}', ' ', '{', ' '] := rfl
  have sepX : " + ".toList = [' ', '+', ' '] := rfl
  have sepY : " }\n".toList = [' ', '}', '\n'] := rfl
  simp only [sepN,sepX,sepY,List.cons_append,List.nil_append] at e
  obtain ⟨hn,rest⟩ := separate e
  simp only [List.cons.injEq,true_and] at rest
  obtain ⟨hx,last⟩ := separate rest
  simp only [List.cons.injEq,true_and] at last
  exact ⟨hx,(separate last).1,hn⟩

/-- Specialize the existential witness in acceptsSource_iff to the actual
    operands and promise in the submitted text. -/
theorem accepts_canonical (b : ByteArray) (x y n : Nat) :
    acceptsSource (source x y n) b = true ↔ observe b x y = some n := by
  rw [acceptsSource_iff]
  constructor
  · rintro ⟨a,c,m,h,_,e⟩
    obtain ⟨rfl,rfl,rfl⟩ := source_injective e
    exact h
  · intro ok
    exact ⟨x,y,n,ok,(sound ok).1,rfl⟩

/-- This fragment uses natural addition with a byte bound. Neither a
    wrapped answer nor a mathematical sum above 255 can be certified. -/
theorem reject_false (b : ByteArray) (x y n : Nat)
    (bad : n ≠ x + y ∨ 256 ≤ x + y) :
    acceptsSource (source x y n) b = false := by
  apply Bool.eq_false_iff.mpr
  intro yes
  obtain ⟨sum,small,_⟩ := sound ((accepts_canonical b x y n).mp yes)
  omega

/-- A different ordered expression cannot pass for the same executable,
    even if it would give the same sum. -/
theorem reject_different {b : ByteArray} {x y n : Nat}
    (ok : acceptsSource (source x y n) b = true)
    {a c m : Nat} (other : a ≠ x ∨ c ≠ y ∨ m ≠ n) :
    acceptsSource (source a c m) b = false := by
  apply Bool.eq_false_iff.mpr
  intro also
  simp only [acceptsSource, decide_eq_true_eq] at ok also
  obtain ⟨rfl,rfl,rfl⟩ := source_injective (Option.some.inj (ok.symm.trans also))
  simp at other

/-- Only for the fixed literal-addition syntax. The mapped entry, scripted
    replies and normal exit service are the ones in the model. -/
theorem accepted_exit {b : ByteArray} {x y n : Nat}
    (ok : acceptsSource (source x y n) b = true) :
    n = x + y ∧ n < 256 ∧
    ∃ l s t, selectLayout b = some l ∧ mapped l b x y = some s ∧
      run 12 s = some t ∧ t.pc = exitTarget ∧
      (∃ status, service ((t.regs 0).extractLsb' 0 32) (.normal status)) ∧
      ∀ status, service ((t.regs 0).extractLsb' 0 32) (.normal status) → status.toNat = n :=
  sound ((accepts_canonical b x y n).mp ok)

end Darwin.TinyClaim
