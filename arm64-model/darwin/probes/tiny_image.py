# SPDX-License-Identifier: Apache-2.0
"""Run from arm64-model with --example or the two 2 + 1 fixtures, older first.

tiny_image.hex records the older linked image as data. To reproduce it
from the file b (bytes) with SHA-256 IMAGES[0], print each nonzero row:

    for i in range(0, len(b), 32):
        if any(b[i:i+32]):
            print(f"{i:05x} {b[i:i+32].hex()}")

Neither mode runs the executable. Both feed the bytes to the same Lean probe.
"""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile


# Foundation stage-a builds 52394788325 and 52912950512, arm64-link --unproved.
BUILDS = (52394788325, 52912950512)
IMAGES = (
    "da84d9be1a2baa51ec7475a5a0ea8184b49edf5fed58b1912b5924653bb02e34",
    "a4b5e9885efb7cb0e36c15e3098cead56d92f2f005aff560e224aae2d056c626",
)


def example():
    image = bytearray(100400)
    for row in Path(__file__).with_suffix(".hex").read_text(encoding="ascii").splitlines():
        offset, data = row.split()
        start = int(offset, 16)
        chunk = bytes.fromhex(data)
        if start < 0 or start >= len(image) or start % 32 or len(chunk) != min(32, len(image) - start):
            raise SystemExit("invalid image row")
        image[start:start+32] = chunk
    return bytes(image)


def read_image(path):
    with open(path, "rb") as stream:
        return stream.read(100561)


def main(paths):
    if paths == ["--example"]:
        images = [example()]
    elif len(paths) == len(IMAGES):
        images = [read_image(path) for path in paths]
    else:
        raise SystemExit("expected --example or older and newer Darwin 2 + 1 images")
    with tempfile.TemporaryDirectory() as work:
        copies = []
        for i, data in enumerate(images):
            if hashlib.sha256(data).hexdigest() != IMAGES[i]:
                raise SystemExit(f"unexpected image {i}")
            copy = Path(work) / str(i)
            copy.write_bytes(data)
            copies.append(copy)
        for i, copy in enumerate(copies):
            print(f"arm64-macos stage-a build {BUILDS[i]} arm64-link --unproved "
                  f"{len(images[i])} bytes SHA-256 {IMAGES[i]}", flush=True)
            subprocess.run(
                ["lake", "env", "lean", "-DwarningAsError=true", "--run",
                 "darwin/probes/tiny_image.lean", str(copy)],
                check=True,
            )


if __name__ == "__main__":
    main(sys.argv[1:])
