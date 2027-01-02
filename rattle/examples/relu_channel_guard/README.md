# ReLU channel guard

Use this diagnostic to separate absent activations on a sample from a disconnected path in a dense feed-forward layer. A channel contributes `v * ReLU(w·x + b)`. A zero output vector v makes the present contribution zero for every finite input. The channel may still receive a gradient through v.

## Running the check

Use the Linux x86-64 Rattle and AnTT 0.1.0-preview.4 releases, with cargo-rattle and antt on PATH and the AnTT library beside the checker. Run `bash verify.sh`. This proves the whole program, checks the tests, compares the proved executable with a reference on 4,096 boundary combinations and checks the independent AnTT file. The program takes six nonnegative u32 observations in this order.

1. Count of nonzero incoming weights
2. Count of nonzero outgoing weights
3. Positive bias flag, either 0 or 1
4. Number of nonzero first moments for these weights and bias
5. Number of differences from the earlier checkpoint for these weights and bias
6. Invalid data flag, nonzero for nonfinite or missing observations

Nonzero counts may be reduced to 1. Never treat a small value as zero. The caller is responsible for the features and their correspondence with the running network.

```bash
target/prove/bin/inspect_channel 0 0 0 0 0 0
target/prove/bin/inspect_channel 1 0 0 0 0 0
```

The first prints 2 and the second prints 0. A malformed call can return no result. Reject missing or unparseable output.

| Code | Meaning |
|---|---|
| 0 | No structural ReLU silence established |
| 1 | Silent now, other evidence prevents a conservative trial |
| 2 | Eligible for an isolated reseeding experiment |
| 3 | Invalid observations |

The Rattle contracts guarantee that code 2 requires zero weights, nonpositive bias, zero first moments and no measured changes. They also reject invalid observations. This is a screening rule. It never edits weights.

To check aggregate counts use `python3 check.py file.jsonl` after proving. The first line must contain a JSON object with `fp32_steps` and `counts`. Keys are decimal codes formed by concatenating the six boolean observations in order, most significant bit first. Values are channel counts. The example checks a 24 × 4,096 model.

## Scope of the mathematical proof

The AnTT file in `logic/src/Lib.antt` proves that changing the incoming path of a channel with zero outgoing weights preserves the initial sum. It also proves a zero-gradient fixed point for a scalar signed-integer ReLU path with momentum SGD, zero starting momentum, no decay and zero derivative at the kink. A worked counterexample shows why a new incoming path can change the next update.

Those exact statements do not cover floating-point rounding, a specific AdamW implementation, shared normalization across channels, or the benefit of an intervention. Evaluate held-out loss, accuracy, stability and run cost before promoting any trial. The command-line parser and Python reference have no formal contract.
