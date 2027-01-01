#!/usr/bin/env bash
# Checks the Rattle logic, the reference front end's proofs and the compiler backend's proofs with
# antt, then has the proved kernel (antt-core) check what antt wrote into its cache. A text that
# antt admits and the proved kernel refuses fails the step.
#
# Usage, from the root of the repository: recheck_proved.sh ANTT ANTT_CORE
# rattle/reference/mounts must be as the repository has them, and x86-model must be there. Needs
# the GNU tools (sed -E -i, sha256sum, truncate): the ones that macOS comes with stop it.
set -euo pipefail
antt=$(realpath "$1") core=$(realpath "$2")
[ -d rattle/logic ] && [ -d x86-model ] || { echo "run this at the root of the repository" >&2; exit 2; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export ANTT_CACHE_DIR=$work/cache

cd rattle
# The model's table of system calls, which the logic imports: the same files that Bazel makes.
eval "$(sed -n '/^model_header() {/,/^# Lists the libraries/p' bootstrap/steps.sh | sed '$d')"
rm -rf build/call-table
X86_MODEL=$PWD/../x86-model write_call_table build/call-table/src
(cd reference && bash ../bootstrap/mounts/generate.sh)

libraries() { # every library under $1 but the table's stub, as antt takes it
  find "$1" -name antt-project.json -not -path 'logic/linux/table/*' | sort | while read -r project; do
    folder=${project%/*}
    if [ -d "$folder/src" ]; then echo "$folder/src"; else echo "$folder"; fi
  done
}
checked=0
folders=()
for library in $(libraries logic) reference bootstrap/proof reference/stage0/src $(libraries compiler/backend); do
  "$antt" check "$library" > "$work/check.log" 2>&1 || { tail -n 40 "$work/check.log"; echo "antt refused $library" >&2; exit 1; }
  # (antt passes such a run, and the proved kernel would not see what was not written)
  if grep -q 'could not write to the cache directory' "$work/check.log"; then
    tail -n 40 "$work/check.log" >&2
    echo "antt could not write what it checked of $library" >&2
    exit 1
  fi
  folders+=("$library")
  checked=$((checked + 1))
done
echo "antt checked $checked libraries"
[ "$checked" -ge 90 ] || { echo "only $checked libraries were found" >&2; exit 1; }

# The proved kernel checks what is in the cache, so every module of these libraries has to be there.
python3 -I - "$ANTT_CACHE_DIR" "${folders[@]}" <<'EOF'
import json, pathlib, sys

cache, sources, bad = pathlib.Path(sys.argv[1]), {}, []
for library in map(pathlib.Path, sys.argv[2:]):
    project = library if (library / "antt-project.json").is_file() else library.parent
    conf = json.loads((project / "antt-project.json").read_text(encoding="utf-8"))
    root = project / conf.get("src", "src" if (project / "src").is_dir() else ".")
    found = sorted(root.rglob("*.antt"))
    if not found:
        bad.append("no source under %s" % library)
    for source in found:
        parts = list(source.relative_to(root).with_suffix("").parts)
        if parts[-1] == "Lib":  # a folder's Lib.antt is the module of the folder
            parts.pop()
        module = ".".join([conf["name"]] + parts)
        if module in sources and sources[module].resolve() != source.resolve():
            bad.append("%s and %s are both the module %s: the cache keeps one" % (sources[module], source, module))
        sources[module] = source
bad += ["not in the cache: %s (%s)" % (m, f) for m, f in sorted(sources.items()) if not (cache / (m + ".oantt")).is_file()]
if bad:
    sys.exit("\n".join(bad[:20] + ["%d such lines" % len(bad)]))
print("all %d modules of the sources are in the cache" % len(sources))
EOF

recheck() { # the proved kernel over the folder $1
  "$core" --kernel proved --arena-nodes 4000000000 --allow-native-ext nat,char,string \
    --allow-axioms Prim.Axiom.lem,Prim.Axiom.ac "$1" > "$work/core.log" 2>&1
}
recheck "$ANTT_CACHE_DIR" || { tail -n 40 "$work/core.log"; echo "the proved kernel refused what antt admitted" >&2; exit 1; }
grep -E 'modules checked|^checked:|^passed' "$work/core.log"

# A control: the same kernel over a cache with one damaged file must refuse it. Without this, a run
# that read nothing would pass. The last byte is cut off: a file's header states how long its body
# is, while a changed byte in the part that no digest covers goes unseen.
file=$(find "$ANTT_CACHE_DIR" -path "$ANTT_CACHE_DIR/records" -prune -o -name '*.oantt' -print -quit)
truncate -s -1 "$file"
status=0
recheck "$ANTT_CACHE_DIR" || status=$?
[ "$status" = 1 ] || {
  tail -n 40 "$work/core.log"
  echo "the proved kernel did not refuse a damaged cache: status $status, not 1" >&2
  exit 1
}
echo "a damaged file was refused"
