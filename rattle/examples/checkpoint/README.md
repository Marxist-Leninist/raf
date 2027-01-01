# A receiver that takes up where it stopped

A sender hands over a record in pieces. If it doesn't hear that a piece arrived, it sends it again, perhaps from an earlier place. `Checkpoint` holds how much of the record the receiver has seen. `accept` takes a piece and where it starts, and gives the part that is new.

| The piece | What `accept` gives |
|---|---|
| goes on after what was seen, or overlaps it | the bytes that are new |
| was seen in full | an empty slice |
| starts after what was seen, so there is a gap | `None` |
| ends after the record's end | `None` |

[`src/main.rt`](src/main.rt) is the program. It stores no bytes: the slice that it gives is part of the one that it was given.

## What is proved

- `resume` gives a checkpoint exactly when `seen` is at most `limit`. Every `Checkpoint` keeps to that, by the invariant `fits` of the type.
- The limit never changes, and the count of seen bytes never goes back.
- `accept` refuses exactly the two cases of the table, and then it changes nothing.
- Otherwise it gives the piece without the bytes that were seen before, and the count becomes the end of the piece, if that is further.

[`proofs/Lib.antt`](proofs/Lib.antt) only names the default tactic, which proves it all.

## Limits

The receiver keeps no copy, so it can't tell if the sender sends other bytes for a place that was seen. The contracts say nothing of a connection, of writing the count to a disk, or of what `main` prints.

## Run it

In this folder, on Linux, with an installed [Rattle](../../docs/FIRST-PROOF.md#1-install-rattle):

```sh
cargo-rattle test
cargo-rattle run | diff expected.txt -
cargo-rattle prove
```

To see a proof fail, let `accept` end with `data.split_at(skip).0`, the bytes that were seen. The program still builds, and `prove` refuses it at the clause `decision`.

In the repository's Bazel workspace, `bazel test //examples/checkpoint:all` proves the program, runs it and compares what it prints with [`expected.txt`](expected.txt).
