#!/usr/bin/env bash
# test_all.sh — Verification & Invariant Audit Suite for all 8 bash-llm stages
# Verifies:
#   1. Valid Bash syntax (`bash -n`)
#   2. Zero subshells `$(...)` & zero external tools (`awk|bc|python|jq|sleep`) in executable code
#   3. Plain-language `--manual` output exits cleanly
#   4. Optional `--full` runs headless `--demo` training + inference across all 8 scripts

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DEMO=0
[[ "${1:-}" == "--full" ]] && RUN_DEMO=1

SCRIPTS=(
    01_bashnn.sh
    02_bashocr.sh
    03_bashseq.sh
    04_bashlm.sh
    05_bashbot.sh
    06_bashvae.sh
    07_bashrag.sh
    08_bashchat.sh
)

echo "=== bash-llm Verification Suite (8 Stages) ==="
for s in "${SCRIPTS[@]}"; do
    path="$SCRIPT_DIR/$s"
    bash -n "$path"
    mlines=$("$path" --manual | wc -l)

    # Strip heredoc manual text & comments, then verify zero subshells & zero external math/loop binaries
    bad=$(awk '/^cat <<'\''EOF'\''/{skip=1;next} /^EOF$/{skip=0;next} !skip && $0 !~ /^[[:space:]]*#/{print NR ":" $0}' "$path" \
          | grep -P '\$\((?!\()|\b(awk|bc|python3?|jq|sleep)\b' || true)
    if [[ -n "$bad" ]]; then
        echo "FAIL $s — invariant violation:"
        echo "$bad"
        exit 1
    fi
    printf "PASS %-16s | syntax: OK | manual: %2d lines | zero-subshell & zero-ext: OK\n" "$s" "$mlines"

    if (( RUN_DEMO == 1 )); then
        t0=$EPOCHREALTIME
        "$path" --demo >/dev/null
        t1=$EPOCHREALTIME
        printf "     └─ --demo headless run: OK (t=%s -> %s)\n" "${t0%.*}" "${t1%.*}"
    fi
done

bash -n "$SCRIPT_DIR/bash-llm.sh"
echo "PASS bash-llm.sh      | launcher syntax: OK"
echo "=== All checks passed! ==="
