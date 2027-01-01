# Rebuild the 2 + 1 Mac image

[tiny_image.hex](tiny_image.hex) records the older linked image as data.
The ARM64 model job reads it without downloading or executing a Mac program.
To run that check from the repository root use `python3 tools/ci/lean.py arm64-model`.

## Compiler and library

Use the `rattle-aarch64-macos` artifact from [rattle-macos-ci run 52394788325](https://github.com/rattle-foundation/rattle/actions/runs/52394788325)
at commit `631d6848a021131ca9f3ddd9b4fa436f4c8cc915`. The downloads expire.
The following SHA-256 values identify the extracted files, including saved copies.

| Artifact | File | SHA-256 |
| --- | --- | --- |
| rattle-aarch64-macos | rattle | `29e1426f7a8ff13d6cbcc75ccbcb3323a68c0d63a584337367e5529d00e3d8bd` |
| rattle-aarch64-macos | libantt_facade.dylib | `2b8dd1755dbd160479a3dd5e9bde44bc9db4d037873e15a8a7b0b60eeb177bac` |

## Source and commands

On an Apple silicon Mac put just those two files together in a fresh directory.
Check them with `shasum -a 256 rattle libantt_facade.dylib` before proceeding.
Run the following in that directory with Bash. Save the source as UTF-8,
including the last newline in app.rt. The small prelude has no final newline.

```bash
set -eu
chmod +x rattle
compiler="$PWD/rattle"
mkdir ordered-images
cd ordered-images
printf '%s' '#[lang = "prelude"] pub mod prelude {}' > lib.rt
cat > app.rt <<'RT'
#[total]
fn main() -> u8 ensures { result ≡ 3 } { 2 + 1 }
RT

build() {
    "$compiler" "$1" --target arm64-macos --threads 1 --crate-name "$2" \
        --library-crates lib --output "$3" "${@:4}"
}
for stage in interface codegen-interface mir; do
    build "$stage" lib "lib.$stage" lib.rt
done
build mir app 2_1.mir app.rt --interface lib.interface --codegen-interface lib.codegen-interface
build arm64-link app 2_1.bin --unproved lib.mir 2_1.mir
shasum -a 256 app.rt 2_1.bin
```

Expected SHA-256 values for the source and the 100,400-byte output

```text
6fa23d83e6e842f0ebc780b3a0900915fcfa65bf2038aef879c00d37be270f02  app.rt
da84d9be1a2baa51ec7475a5a0ea8184b49edf5fed58b1912b5924653bb02e34  2_1.bin
```

To compare against the checked-in file, run the following from the same
`ordered-images` directory with the absolute path to [tiny_image.hex](tiny_image.hex).

```bash
python3 - <<'PY' > rebuilt.hex
from pathlib import Path
data = Path("2_1.bin").read_bytes()
for i in range(0, len(data), 32):
    row = data[i:i + 32]
    if any(row):
        print(f"{i:05x} {row.hex()}")
PY
cmp rebuilt.hex /absolute/path/to/arm64-model/darwin/probes/tiny_image.hex
```

The link uses `--unproved`. Matching bytes reproduce the fixture.
The model checks a canonical literal expression and the status if exit
completes normally under its assumptions. This leaves compiler correctness
and native execution outside the claim.
