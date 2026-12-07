#!/usr/bin/env bash
# Run run_anatomy.sh on many patients, N at a time, then print the report.
#
# Usage: run_anatomy_batch.sh -r ROOT --cine-base DIR [-j 3] [--sync-to user@host:/path] [PID ...]
#   --cine-base  folder with one sub-folder per patient (<PID>/<PID>_SAX.nii.gz ...)
#   PIDs         default: every sub-folder of --cine-base
#   -j           patients run in parallel (default 3; each one uses ~5 GB RAM
#                and 1-2 cores for most steps)
#   --sync-to    after each finished patient (exit 0): copy its folder there, check, delete
#                locally (sync_case.sh); keeps the local disk small
# Per-patient output: ROOT/batch_logs/<PID>.txt. A patient that stops does
# not stop the others. Report: anatomy_report.sh ROOT
set -uo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=""; BASE=""; J=3; SYNC=""; PIDS=()
while [ $# -gt 0 ]; do
  case $1 in
    -r) ROOT=$2; shift 2;;
    --cine-base) BASE=$2; shift 2;;
    -j) J=$2; shift 2;;
    --sync-to) SYNC=$2; shift 2;;
    -h|--help) sed -n '2,12p' "$0"; exit 0;;
    *) PIDS+=("$1"); shift;;
  esac
done
[ -n "$ROOT" ] && [ -n "$BASE" ] || { echo "need -r ROOT --cine-base DIR"; exit 2; }
[ ${#PIDS[@]} -gt 0 ] || mapfile -t PIDS < <(ls "$BASE")
mkdir -p "$ROOT/batch_logs"
echo "$(date '+%F %T') batch: ${#PIDS[@]} patients, $J at a time"
printf '%s\n' "${PIDS[@]}" | xargs -P "$J" -I{} bash -c \
  '"$0" -r "$1" -p {} --cine-dir "$2/{}" > "$1/batch_logs/{}.txt" 2>&1; rc=$?
   echo "$(date "+%F %T") {} exit $rc"
   [ -n "$3" ] && [ $rc -eq 0 ] && "$(dirname "$0")/sync_case.sh" "$1" {} "$3"' \
  "$T/run_anatomy.sh" "$ROOT" "$BASE" "$SYNC"
"$T/anatomy_report.sh" "$ROOT"
