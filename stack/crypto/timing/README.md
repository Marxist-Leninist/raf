# Test programs for timing

Small programs that give a secret to the functions of this crate, for a tool that compares what a program does
with one secret and with another. They print nothing. Each holds the marker `RATTLESTACK-TIMING-SECRET-BYTES!`
where the secret goes.

| Program | What it runs |
|---|---|
| `compare` | `ct::eq` with zeros and with itself |
| `hashing` | SHA-256, SHA-384, SHA-512, SHA3-256 and SHA3-512 of 200 secret bytes |
| `keys` | HMAC-SHA-256 and HMAC-SHA-512 with a short and a long key, `verify` of a right and a wrong tag, HKDF, PBKDF2 |
| `sealing` | ChaCha20-Poly1305: seal, open, and a forged tag |
| `aesgcm` | AES-256-GCM: seal, open, and a forged tag. AES-128-GCM: seal |
| `exchange` | X25519: a public key and a shared secret |
| `p256sign` | ECDSA P-256: a public key and a signature |
| `p256dh` | ECDH P-256: a shared secret |
| `mlkem` | ML-KEM-768: encapsulate, decapsulate, and a forged ciphertext |
| `leaky` | A control: a comparison that stops at the first difference. A tool that works **has to catch it** |

## Run them

They were written for [`timing_leaks.py`](https://github.com/rattle-stack/tools/tree/98eb6ff/timing), one Python file
that needs Linux on x86-64, Python 3.11, Valgrind and `objdump`. It puts six secrets in place of the marker, runs
each copy under Valgrind, and compares every instruction address and memory address from the start of `main`.

```sh
cd stack/crypto/timing
cargo-rattle build --release
python3 timing_leaks.py --crate crypto:: --coverage target/release/sealing
python3 timing_leaks.py --expect-leak target/release/leaky
```

Three things to know:

- **P-256 needs keys in its range.** Give `p256sign` and `p256dh` secrets from 1 to n - 1, each with `--secret HEX`.
  The built-in six include 0 and 2^256 - 1, which are refused.
- **A division is reported, and may be public.** The tool can't see which numbers are divided. In these programs
  they are the length of a message (`sha2::pad`, `Poly1305::update`) and a word index with the length of the key
  (the AES key schedule). `--public-division` names a function that you have read.
- **ML-KEM's secret vector is the same in every run.** The crate derives it and the public matrix from one seed,
  so another seed would change public values too. The message and the rejection secret do change.

## What a run says

It is a test, not a proof. It covers the secrets, the lengths and the paths that ran, in one build. It does not
cover caches shared with other programs, speculation, power use, or secrets left in memory. No program here
runs RSA, P-384, SHA-1, HMAC-SHA-384, SHAKE, `hkdf::expand_label`, ECDSA verification or AES-128-GCM's `open`.
