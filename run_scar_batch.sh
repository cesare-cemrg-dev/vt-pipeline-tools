#!/usr/bin/env bash
# Run run_scar.sh on many patients, N at a time.
#
# Usage: run_scar_batch.sh -r ROOT -l LIST [-j 2]
#   LIST  text file, one patient per line: PID [LGE_REL]
#         LGE_REL (optional) is passed as --lge (relative to SERVER_SRC);
#         without it the session plan's LGE is used. '#' starts a comment.
#   -j    patients in parallel (default 2: the GPU trains both at once;
#         about 18 min per patient with 2 in parallel, tested 2026-12-10)
# Each finished patient is synced to the server and deleted locally by
# run_scar.sh itself. Per-patient output: ROOT/batch_logs/<PID>.txt.
# A patient that stops does not stop the others.
set -uo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=""; LIST=""; J=2
while [ $# -gt 0 ]; do
  case $1 in
    -r) ROOT=$2; shift 2;;
    -l) LIST=$2; shift 2;;
    -j) J=$2; shift 2;;
    -h|--help) sed -n '2,12p' "$0"; exit 0;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
[ -n "$ROOT" ] && [ -f "$LIST" ] || { echo "need -r ROOT -l LIST"; exit 2; }
mkdir -p "$ROOT/batch_logs"
n=$(grep -cvE '^\s*(#|$)' "$LIST")
echo "$(date '+%F %T') scar batch: $n patients, $J at a time"
grep -vE '^\s*(#|$)' "$LIST" | while read -r pid rest; do printf '%s\t%s\n' "$pid" "$rest"; done |
  xargs -P "$J" -d '\n' -I{} bash -c '
    pid=${1%%$'"'"'\t'"'"'*}; lge=${1#*$'"'"'\t'"'"'}
    args=(-r "$2" -p "$pid"); [ -n "$lge" ] && args+=(--lge "$lge")
    "$0" "${args[@]}" > "$2/batch_logs/$pid.txt" 2>&1; rc=$?
    echo "$(date "+%F %T") $pid exit $rc"' \
  "$T/run_scar.sh" {} "$ROOT"
echo "$(date '+%F %T') scar batch finished"
grep -l "STOP" "$ROOT"/batch_logs/*.txt 2>/dev/null | sed 's#.*/##; s/\.txt$//' | sed 's/^/stopped: /'
