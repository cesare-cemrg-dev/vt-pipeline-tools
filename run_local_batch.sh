#!/usr/bin/env bash
# Both arms (anatomy, then scar) for a few patients, all on this machine:
# no server, no sync. Made for "copy ~10 cases in, process, delete the sources".
#
# Usage: run_local_batch.sh -r ROOT -l LIST [--intake-only] [--serial] [--frame N]
#
#   ROOT  work folder with config.yaml and config/ (copy them from an existing
#         root; the tool paths must be this machine's; see Install_instructions.md)
#   LIST  tab-separated, one patient per line ('#' = comment):
#           PID <TAB> SAX <TAB> 2CH <TAB> 4CH [<TAB> LGE]
#         each entry: a .nii.gz file (3D, or a 4D cine: cut to one frame), or a
#         folder holding ONE DICOM series (converted with dicom_to_nii.py /
#         dcm2niix; cines cut to one frame).
#         Spaces in paths are fine; tabs are not.
#         Without LGE only arm 1 runs.
#   --intake-only  copy and check the inputs, then stop
#   --frame N      cine frame to use for DICOM and 4D NIfTI cines (default 0 = earliest
#                  trigger time, normally end-diastole)
#   --serial       one arm at a time (default: arm 2 of a patient runs while
#                  arm 1 of the next patient runs)
#
# 1. intake: every input is copied into ROOT (cine -> <PID>/anatomy/CINE_image_*,
#    LGE -> lge_src/<PID>_lge_scanner.nii.gz) and compared byte by byte.
#    After "intake done" the source files are no longer needed: you can
#    delete them. ROOT/intake.tsv records the source paths and md5 sums.
# 2. per patient: run_anatomy.sh, then (if it ends cleanly and there is an
#    LGE) run_scar.sh --lge-file, in the background while arm 1 of the next
#    patient runs (one arm 2 at a time). An arm that already finished is
#    skipped, so the same command resumes after a stop or a fix.
#    Logs: ROOT/batch_logs/<PID>_arm1.txt, <PID>_arm2.txt.
# 3. status table: one line per patient (ROOT/local_status.txt).
#
# A stopped patient does not stop the others. Fix it, then either run the
# arm script with --from STEP (the stop message gives the command) or run
# this batch again.
set -uo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=""; LIST=""; INTAKE_ONLY=""; SERIAL=""; FRAME=0
while [ $# -gt 0 ]; do
  case $1 in
    -r) ROOT=$2; shift 2;;
    -l) LIST=$2; shift 2;;
    --intake-only) INTAKE_ONLY=1; shift;;
    --serial) SERIAL=1; shift;;
    --frame) FRAME=$2; shift 2;;
    -h|--help) sed -n '2,34p' "$0"; exit 0;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
[ -n "$ROOT" ] && [ -f "$LIST" ] || { echo "need -r ROOT -l LIST"; exit 2; }
ROOT=$(cd "$ROOT" && pwd)
[ -f "$ROOT/config.yaml" ] && [ -d "$ROOT/config" ] ||
  { echo "no $ROOT/config.yaml or config/: copy them from an existing root first"; exit 2; }
mkdir -p "$ROOT/batch_logs" "$ROOT/lge_src"
# the cemrg-bivbuilder env (python for the DICOM conversion), as in run_anatomy.sh
ENV_BIN="${BIVBUILDER_ENV:-/home/cc14/Libraries/anaconda3/envs/cemrg-bivbuilder}/bin"
[ -x "$ENV_BIN/python" ] && export PATH="$ENV_BIN:$PATH"

touch "$ROOT/LOCAL_ONLY"   # run_scar.sh: never copy from or to the server

# ----------------------------------------------------------------- intake
PIDS=(); HAS_LGE=(); bad=0
copy() {   # src dst kind: a .nii.gz is copied (unless identical) and compared;
           # a DICOM series folder is converted (dicom_to_nii.py, kind cine|lge)
  if [ -d "$1" ]; then
    out=$(python "$T/dicom_to_nii.py" "$1" "$2" --kind "$3" --frame "$FRAME" 2>&1) ||
      { echo "  DICOM CONVERSION FAILED: $1: $(echo "$out" | tail -1)"; return 1; }
    echo "    $out"; return 0
  fi
  [ -f "$1" ] || { echo "  MISSING $1"; return 1; }
  case $1 in *.nii.gz) ;; *) echo "  NOT .nii.gz or a DICOM series folder: $1"; return 1;; esac
  cmp -s "$1" "$2" && return 0
  out=$(python "$T/nii_frame.py" "$1" "$2" --kind "$3" --frame "$FRAME" 2>&1) ||
    { echo "  BAD NIFTI: $1: $(echo "$out" | tail -1)"; return 1; }
  if [ -n "$out" ]; then echo "    $out"      # 4D cine, cut to one frame
  else cmp -s "$1" "$2" || { echo "  COPY DIFFERS: $2"; return 1; }; fi
}
srcsum() {   # md5 of a file, or of the sorted md5 list of a DICOM folder's files
  if [ -d "$1" ]; then find "$1" -type f -exec md5sum {} + | cut -d' ' -f1 | sort | md5sum | cut -d' ' -f1
  else md5sum < "$1" | cut -d' ' -f1; fi
}
echo "$(date '+%F %T') intake from $LIST"
while IFS=$'\t' read -r pid sax ch2 ch4 lge _; do
  case $pid in ''|\#*) continue;; esac
  A="$ROOT/$pid/anatomy"; mkdir -p "$A"; ok=1
  copy "$sax" "$A/CINE_image_SAX.nii.gz" cine || ok=0
  copy "$ch2" "$A/CINE_image_CH2.nii.gz" cine || ok=0
  copy "$ch4" "$A/CINE_image_CH4.nii.gz" cine || ok=0
  if [ -n "${lge:-}" ]; then copy "$lge" "$ROOT/lge_src/${pid}_lge_scanner.nii.gz" lge || ok=0; fi
  if [ $ok -eq 1 ]; then
    for f in "$sax" "$ch2" "$ch4" ${lge:+"$lge"}; do
      printf '%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$pid" "$(srcsum "$f")" "$([ -d "$f" ] && echo "dicom:$f (frame $FRAME for cines)" || echo "$f")"
    done >> "$ROOT/intake.tsv"
    PIDS+=("$pid"); HAS_LGE+=("${lge:+1}")
    echo "  $pid ok${lge:+ (with LGE)}"
  else
    echo "  $pid NOT taken in"; bad=$((bad + 1))
  fi
done < "$LIST"
msg=""; [ $bad -gt 0 ] && msg=", $bad NOT taken in (see above)"
echo "$(date '+%F %T') intake done: ${#PIDS[@]} patients copied and checked$msg"
[ ${#PIDS[@]} -gt 0 ] && echo "  the source files of these patients are no longer needed"
[ -n "$INTAKE_ONLY" ] && exit 0

# ---------------------------------------------------------------- process
arm1_done() { grep -q "^model: clean" "$ROOT/$1/anatomy/pipeline_summary.txt" 2>/dev/null &&
              [ -f "$ROOT/$1/anatomy/model/refined/$1_myo_world.vtk" ]; }
arm2_done() { tail -1 "$ROOT/$1/scar/pipeline_summary.txt" 2>/dev/null | grep -q "^lvonly: kept"; }
run_arm2() {   # pid: arm 2, with start and end lines in the batch output
  echo "$(date '+%F %T') $1 arm 2 ..."
  "$T/run_scar.sh" -r "$ROOT" -p "$1" --lge-file "$ROOT/lge_src/${1}_lge_scanner.nii.gz" \
    >> "$ROOT/batch_logs/${1}_arm2.txt" 2>&1
  echo "$(date '+%F %T') $1 arm 2 exit $?"
}
# Arm 2 of a patient runs in the background while arm 1 of the next patient
# runs (arm 1 is mostly one CPU core, arm 2 mostly the GPU), one arm 2 at a
# time. --serial: one arm at a time.
A2PID=""
for i in "${!PIDS[@]}"; do
  pid=${PIDS[$i]}
  if arm1_done "$pid"; then
    echo "$(date '+%F %T') $pid arm 1 already done"
  else
    echo "$(date '+%F %T') $pid arm 1 ..."
    "$T/run_anatomy.sh" -r "$ROOT" -p "$pid" >> "$ROOT/batch_logs/${pid}_arm1.txt" 2>&1
    echo "$(date '+%F %T') $pid arm 1 exit $?"
  fi
  arm1_done "$pid" || continue
  [ -n "${HAS_LGE[$i]}" ] || continue
  if arm2_done "$pid"; then
    echo "$(date '+%F %T') $pid arm 2 already done"; continue
  fi
  [ -n "$A2PID" ] && wait "$A2PID"            # one arm 2 at a time
  if [ -n "$SERIAL" ]; then run_arm2 "$pid"; else run_arm2 "$pid" & A2PID=$!; fi
done
[ -n "$A2PID" ] && wait "$A2PID"

# ----------------------------------------------------------------- status
last() { tail -1 "$1" 2>/dev/null | cut -c1-110; }
{
  printf '%s\t%s\t%s\n' PID "arm 1 (anatomy)" "arm 2 (scar)"
  for i in "${!PIDS[@]}"; do
    pid=${PIDS[$i]}
    a1=$(arm1_done "$pid" && echo done || last "$ROOT/$pid/anatomy/pipeline_summary.txt")
    if [ -z "${HAS_LGE[$i]}" ]; then a2="no LGE"
    elif arm2_done "$pid"; then a2=done
    elif [ -f "$ROOT/$pid/scar/pipeline_summary.txt" ]; then a2=$(last "$ROOT/$pid/scar/pipeline_summary.txt")
    else a2="not run"; fi
    printf '%s\t%s\t%s\n' "$pid" "${a1:-not run}" "$a2"
  done
} | tee "$ROOT/local_status.txt" | column -t -s $'\t'
echo "status: $ROOT/local_status.txt"
