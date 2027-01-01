-- SPDX-License-Identifier: Apache-2.0
import Darwin.TinyClaim

open A64 Darwin.TinyImage Darwin.Stream

/-- Give this probe the unmodified 2 + 1 executable from either layout.
    All controls change the model input in memory only. -/
def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "expected the 2 + 1 Darwin image")
  let b ← IO.FS.readBinFile path
  -- SHA-256 of the exact UTF-8 source, including the final newline
  -- 6fa23d83e6e842f0ebc780b3a0900915fcfa65bf2038aef879c00d37be270f02
  let original := "#[total]\nfn main() -> u8 ensures { result ≡ 3 } { 2 + 1 }\n".toUTF8
  let reversed := "#[total]\nfn main() -> u8 ensures { result ≡ 3 } { 1 + 2 }\n".toUTF8
  let wrong := "#[total]\nfn main() -> u8 ensures { result ≡ 4 } { 2 + 1 }\n".toUTF8
  unless Darwin.TinyClaim.acceptsSource original b do
    throw (IO.userError "wrong source for 2 + 1")
  if Darwin.TinyClaim.acceptsSource wrong b || Darwin.TinyClaim.acceptsSource reversed b then
    throw (IO.userError "false postcondition or reversed inputs")
  -- Exchange MOVZ immediates 2 and 1, keeping destinations x0 and x1.
  -- The result stays 3. Only the reversed expression should match now.
  let swapped := (b.set! 0xc01c 0x20).set! 0xc020 0x41
  unless Darwin.TinyClaim.acceptsSource reversed swapped do
    throw (IO.userError "wrong source for the modified image")
  if Darwin.TinyClaim.acceptsSource original swapped then
    throw (IO.userError "original expression accepted after the exchange")
  -- The field boundaries matter. Both pairs concatenate to 111 and sum to 12.
  let split := (b.set! 0xc01c 0x20).set! 0xc020 0x61
  let split := split.set! 0xc021 0x01
  let one := "#[total]\nfn main() -> u8 ensures { result ≡ 12 } { 1 + 11 }\n".toUTF8
  let eleven := "#[total]\nfn main() -> u8 ensures { result ≡ 12 } { 11 + 1 }\n".toUTF8
  unless Darwin.TinyClaim.acceptsSource one split &&
      !(Darwin.TinyClaim.acceptsSource eleven split) do
    throw (IO.userError "wrong decimal field boundary")
  -- Genuine zero must pass even though a wrapped zero below must fail.
  let zeros := (b.set! 0xc01c 0).set! 0xc020 1
  let zeroSum := "#[total]\nfn main() -> u8 ensures { result ≡ 0 } { 0 + 0 }\n".toUTF8
  unless Darwin.TinyClaim.acceptsSource zeroSum zeros do
    throw (IO.userError "zero operands and zero result")
  -- Change MOVZ x0 to 254, then 255. The second operand stays 1.
  let edge := (b.set! 0xc01c 0xc0).set! 0xc01d 0x1f
  let overflow := edge.set! 0xc01c 0xe0
  let exact := "#[total]\nfn main() -> u8 ensures { result ≡ 255 } { 254 + 1 }\n".toUTF8
  let wrapped := "#[total]\nfn main() -> u8 ensures { result ≡ 0 } { 255 + 1 }\n".toUTF8
  let wide := "#[total]\nfn main() -> u8 ensures { result ≡ 256 } { 255 + 1 }\n".toUTF8
  unless Darwin.TinyClaim.acceptsSource exact edge &&
      !(Darwin.TinyClaim.acceptsSource wrapped overflow) &&
      !(Darwin.TinyClaim.acceptsSource wide overflow) do
    throw (IO.userError "source claim at the byte boundary")
  let some l := selectLayout b | throw (IO.userError "unknown layout")
  let some s := reach l b 2 1 | throw (IO.userError "entry refused")
  let some t := run 12 s | throw (IO.userError "no exit")
  unless t.pc == Darwin.Stream.exitTarget && t.regs 0 == 3 do
    throw (IO.userError "wrong exit")
  let other := match l with
    | .textOnly => Layout.withConst
    | .withConst => Layout.textOnly
  unless (reach other b 2 1).isNone && (reach l b 1 2).isNone do
    throw (IO.userError "wrong layout or swapped operands accepted")
  let dup := b.extract 0 40 ++ b.extract 112 128 ++ b.extract 56 b.size
  unless (reach l dup 2 1).isNone do throw (IO.userError "duplicate __TEXT")
  let some s' := mapped l b 2 1 | throw (IO.userError "mapped entry refused")
  let some t' := run 12 s' | throw (IO.userError "no mapped exit")
  unless t'.pc == t.pc && t'.regs 0 == t.regs 0 do throw (IO.userError "different mapped exit")
  let m := mappedEntry b
  unless (initial b).mem (base+0x18004) == some 32 &&
        m.mem (base+0x18004) == some 0 && m.mem (base+0x24004) == some 32 do
      throw (IO.userError "expected separate BSS and link bytes")
  let extra := match l with
    | .textOnly => []
    | .withConst =>
        [176,488,568].flatMap (fun a => [a+32,a+40,a+48,a+64])
  let fields := [24,32,40,48].map (l.linkCmd + ·) ++ [20,0xa8,l.mainCmd+8,l.dataCmd+32,l.dataCmd+64,l.linkCmd+84,
                 0x10080,0x1800c,0x18010,
                 l.dataCmd+56,l.dataCmd+60,
                 40,0x70,l.dataCmd+8,l.linkCmd+8,l.dataCmd-80,l.dataCmd+72,
                 l.dataCmd-48,l.dataCmd-40,l.dataCmd-32] ++ extra
  for i in fields do
    unless (mapped l (b.set! i (b[i]! ^^^ 1)) 2 1).isNone do
      throw (IO.userError s!"changed field accepted at {i}")
  IO.println "arm64-macos model only. Canonical 2 + 1 template matches the image. No source semantics or compiler verdict."
  IO.println "Modeled from entry at offset 0xc038 to the exit call. Assumes preferred base, binding and scripted mmap and signal replies."
  IO.println "If the exit service completes normally under its contract, status is 3. Interruption or divergence is possible."
  IO.println s!"PASS {repr l} entry, 2 + 1, {fields.length+3} image controls, 11 source checks"
