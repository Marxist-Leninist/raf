-- SPDX-License-Identifier: Apache-2.0
import Darwin.TinyReturn

open Darwin.TinyReturn

def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "expected a tiny Darwin image")
  let b ← IO.FS.readBinFile path
  unless (Darwin.TinyReturn.reachBody b).isSome do throw (IO.userError "verdict image refused")
  for i in [0x2c0,0xc01c,0xc020,0xc024,0xc028,0xc02c,0xc030,0xc034,
            0xc268,0xc26c,0xc270,0xc274,0xc278,0x10000,0x98,0x118,0x168,0x2e8,98829,0x10030,0x102f0,0x2d0,0x2d8,0x1ec] do
    if (Darwin.TinyReturn.reachBody (b.set! i (b[i]! ^^^ 0x20))).isSome then
      throw (IO.userError s!"change accepted {i}")
  IO.println "PASS selected entry through exit, 24 controls"
  unless (reachSum b 2 1).isSome && (reachSum b 1 2).isNone do
    throw (IO.userError "the operand order matters even for equal sums")
  -- Only edit the two MOVZ immediates in memory. These are synthetic model
  -- inputs, never signed images for the operating system to execute.
  let swapped := (b.set! 0xc01c 0x20).set! 0xc020 0x41
  unless (reachSum swapped 1 2).isSome && (reachSum swapped 2 1).isNone &&
      (reachBody swapped).isNone do throw (IO.userError "swapped loads")
  let edge := (b.set! 0xc01c 0xc0).set! 0xc01d 0x1f
  unless (reachSum edge 254 1).isSome do throw (IO.userError "sum of 255")
  let overflow := edge.set! 0xc01c 0xe0
  unless (reachSum overflow 255 1).isNone do throw (IO.userError "sum of 256")
  IO.println "PASS ordered loads and byte boundary"
