#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
cargo-rattle prove --no-cache --message-format json
cargo-rattle test
cargo-rattle status
python3 check.py "$@"
lib="$(dirname "$(realpath "$(command -v antt)")")/lib"
test -d "$lib"
stage=$(mktemp -d)
mkdir "$stage/src"
cp logic/src/Lib.antt "$stage/src/"
python3 -c 'import json,sys; print(json.dumps({"name":"dormant","mounts":{"std":sys.argv[1]}}))' "$lib" > "$stage/antt-project.json"
cd "$stage"
antt check --no-cache src
