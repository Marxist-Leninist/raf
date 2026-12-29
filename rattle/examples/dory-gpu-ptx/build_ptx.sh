#!/usr/bin/env bash
set -euo pipefail

# Reproducible build of upgraded emit_ptx + pure-Rattle Dory 2.0 GPU kernels.
# Usage: ./build_ptx.sh <rattle_seed_bin> <work_dir>
SEED="${1:?usage: build_ptx.sh <rattle_seed_bin> <work_dir>}"
WORK="${2:-/tmp/dory-gpu-ptx-build}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RATTLE_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

mkdir -p "$WORK/emit_ptx" "$WORK/core" "$WORK/out"
cd "$RATTLE_ROOT"
# shellcheck disable=SC1091
source bootstrap/steps.sh

echo "[1/4] Compiling emit_ptx (with SM 75+ PTX builtins)..."
compile "$SEED" "$WORK/emit_ptx" compiler/cli/emit_ptx
link "$SEED" "$WORK/emit_ptx" emit_ptx
chmod +x "$WORK/emit_ptx/emit_ptx"

echo "[2/4] Compiling matching rattle_bodies driver (same compiler_source::HASH)..."
mkdir -p "$WORK/rattle_bodies"
cp -n "$WORK/emit_ptx"/*.interface "$WORK/emit_ptx"/*.codegen-interface "$WORK/emit_ptx"/*.object "$WORK/rattle_bodies/" 2>/dev/null || true
"$SEED" object --baseline --crate-name rattle_bodies \
  --interface "$WORK/emit_ptx/cli.interface" --codegen-interface "$WORK/emit_ptx/cli.codegen-interface" \
  --interface "$WORK/emit_ptx/mir_library.interface" --codegen-interface "$WORK/emit_ptx/mir_library.codegen-interface" \
  --interface "$WORK/emit_ptx/std.interface" --codegen-interface "$WORK/emit_ptx/std.codegen-interface" \
  --interface "$WORK/emit_ptx/core.interface" --codegen-interface "$WORK/emit_ptx/core.codegen-interface" \
  --output "$WORK/rattle_bodies/rattle_bodies.object" \
  "$SCRIPT_DIR/rattle_bodies_main.rt"
# Remove emit_ptx.object in rattle_bodies link dir to avoid duplicate main
rm -f "$WORK/rattle_bodies/emit_ptx.object"
link "$SEED" "$WORK/rattle_bodies" rattle_bodies
chmod +x "$WORK/rattle_bodies/rattle_bodies"

echo "[3/4] Caching core.{interface,codegen-interface,bodies}..."
"$WORK/rattle_bodies/rattle_bodies" interface --crate-name core --output "$WORK/core/core.interface" library/core/src/lib.rt
"$WORK/rattle_bodies/rattle_bodies" codegen-interface --crate-name core --output "$WORK/core/core.codegen-interface" library/core/src/lib.rt
"$WORK/rattle_bodies/rattle_bodies" bodies --crate-name core --output "$WORK/core/core.bodies" library/core/src/lib.rt

echo "[4/4] Emitting dory_kernels_v3.ptx..."
"$WORK/rattle_bodies/rattle_bodies" bodies \
  --crate-name dory_kernels_v3 \
  --lossy-casts dory_kernels_v3 \
  --interface "$WORK/core/core.interface" \
  --codegen-interface "$WORK/core/core.codegen-interface" \
  --output "$WORK/out/dory_kernels_v3.bodies" \
  "$SCRIPT_DIR/src/lib.rt"

"$WORK/emit_ptx/emit_ptx" \
  --crate-name dory_kernels_v3 \
  --output "$WORK/out/dory_kernels_v3.ptx" \
  "$WORK/out/dory_kernels_v3.bodies" \
  "$WORK/core/core.bodies"

sha256sum "$WORK/out/dory_kernels_v3.ptx"
if command -v ptxas >/dev/null 2>&1; then
  ptxas --gpu-name=sm_75 -O3 -v "$WORK/out/dory_kernels_v3.ptx" -o "$WORK/out/dory_kernels_v3.cubin"
  sha256sum "$WORK/out/dory_kernels_v3.cubin"
fi
