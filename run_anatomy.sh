#!/usr/bin/env bash
# Arm 1 (anatomy) of cemrg-bivbuilder for one patient, with the
# vt-pipeline-tools checks and fixes between the bivbuilder steps.
#
# Usage: run_anatomy.sh -r ROOT -p PID [--cine-dir DIR] [--from STEP] [--to STEP]
#                       [--min-wall 1.5]
#
#   ROOT        project folder with config.yaml (smooth.padding should be 10)
#   --cine-dir  folder with <PID>_SAX/_2CH/_4CH.nii.gz; copied to
#               <ROOT>/<PID>/anatomy/CINE_image_SAX/CH2/CH4.nii.gz when those
#               are missing or differ
#   --from/--to run only part of the steps (e.g. --from smooth after a fix)
#   --min-wall  minimum wall in mm (true mm: smoothing is axis-aligned).
#               If the voxel topology or the mesh is not clean, the walls
#               step is repeated once with 2.0 mm.
#
# Steps: stage flip segment labels gaps refine shell smooth walls mesh valves model
#
# The script stops (exit 1) when something needs a look, and says why. Then
# fix it and continue with --from <step>. Every run appends to
# <ROOT>/<PID>/anatomy/pipeline_log.txt; the last result line per step goes
# to <ROOT>/<PID>/anatomy/pipeline_summary.txt.
set -uo pipefail

# the cemrg-bivbuilder conda env (override with BIVBUILDER_ENV=/path/to/env)
ENV_BIN="${BIVBUILDER_ENV:-/home/cc14/Libraries/anaconda3/envs/cemrg-bivbuilder}/bin"
[ -x "$ENV_BIN/bivbuilder" ] && export PATH="$ENV_BIN:$PATH"
command -v bivbuilder >/dev/null || { echo "bivbuilder not found: set BIVBUILDER_ENV"; exit 2; }

# smoothing loop on the GPU (segtools + torch); without torch or a GPU segtools
# warns and uses the CPU, same result. SEGTOOLS_SMOOTH_DEVICE=cpu forces the CPU.
export SEGTOOLS_SMOOTH_DEVICE=${SEGTOOLS_SMOOTH_DEVICE:-cuda}

STEPS=(stage flip segment labels gaps refine shell smooth walls mesh valves model)
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=""; PID=""; CINE=""; FROM=stage; TO=model; MINWALL=1.5
while [ $# -gt 0 ]; do
  case $1 in
    -r) ROOT=$2; shift 2;;
    -p) PID=$2; shift 2;;
    --cine-dir) CINE=$2; shift 2;;
    --from) FROM=$2; shift 2;;
    --to) TO=$2; shift 2;;
    --min-wall) MINWALL=$2; shift 2;;
    -h|--help) sed -n '2,24p' "$0"; exit 0;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
[ -n "$ROOT" ] && [ -n "$PID" ] || { echo "need -r ROOT -p PID"; exit 2; }
ROOT=$(cd "$ROOT" && pwd)
A="$ROOT/$PID/anatomy"; mkdir -p "$A"
LOG="$A/pipeline_log.txt"; SUM="$A/pipeline_summary.txt"
exec > >(tee -a "$LOG") 2>&1

idx() { local i; for i in "${!STEPS[@]}"; do [ "${STEPS[$i]}" = "$1" ] && echo "$i"; done; }
I_FROM=$(idx "$FROM"); I_TO=$(idx "$TO")
[ -n "$I_FROM" ] && [ -n "$I_TO" ] || { echo "unknown step; steps: ${STEPS[*]}"; exit 2; }
want() { local i; i=$(idx "$1"); [ "$i" -ge "$I_FROM" ] && [ "$i" -le "$I_TO" ]; }
q() { grep -v '^\[cemrg_bivbuilder.config\]'; }
B() { "$@" -r "$ROOT" -p "$PID" 2>&1 | q; return "${PIPESTATUS[0]}"; }
note() { echo "$1: $2" >> "$SUM"; echo ">>> $1: $2"; }
stop() { note "$1" "STOP: $2"; echo "!!! [$PID] stopped at '$1': $2"; echo "    fix it, then: $0 -r $ROOT -p $PID --from $1"; exit 1; }
head_() { echo; echo "=== [$PID] $1   $(date '+%F %T')"; }

echo; echo "################ $PID  run $(date '+%F %T')  steps $FROM..$TO  min-wall $MINWALL"

# ------------------------------------------------------------------ stage
if want stage; then
  head_ stage
  pad=$(B bivbuilder config get smooth.padding | tail -1 | grep -oE '[0-9]+$')
  [ "${pad:-0}" -ge 5 ] || stop stage "smooth.padding is ${pad:-?}; set it to 10 (bivbuilder config set smooth.padding 10 -r ROOT)"
  [ -f "$ROOT/$PID/subject.yaml" ] || B bivbuilder config init | tail -1
  for v in SAX:SAX 2CH:CH2 4CH:CH4; do
    s=${v%%:*}; d=${v##*:}
    if [ -n "$CINE" ]; then
      # --cine-dir wins: (re)copy when missing or different from the source
      cmp -s "$CINE/${PID}_$s.nii.gz" "$A/CINE_image_$d.nii.gz" && continue
      [ -f "$A/CINE_image_$d.nii.gz" ] && echo "  CINE_image_$d replaced by $CINE/${PID}_$s.nii.gz"
      cp "$CINE/${PID}_$s.nii.gz" "$A/CINE_image_$d.nii.gz" || stop stage "cannot copy ${PID}_$s.nii.gz"
    else
      [ -f "$A/CINE_image_$d.nii.gz" ] || stop stage "no $A/CINE_image_$d.nii.gz and no --cine-dir"
    fi
  done
  note stage "cine images in place, padding $pad"
fi

# ------------------------------------------------------------------- flip
if want flip; then
  head_ "flip (check_sax_flip)"
  out=$(python "$T/check_sax_flip.py" "$A" --png "$A/check_sax_flip.png"); rc=$?; echo "$out"
  [ $rc -eq 3 ] && stop flip "INPUT ERROR in the cine images"
  [ $rc -eq 0 ] || stop flip "CHECK BY EYE: look at $A/check_sax_flip.png, then: bivbuilder config set flip_sax true|false -r ROOT -p PID; continue with --from segment"
  flip=$(echo "$out" | sed -n 's/^flip_sax: //p')
  B bivbuilder config set flip_sax "$flip" | tail -1
  note flip "flip_sax $flip ($(echo "$out" | grep 'mean gap'))"
fi

# ---------------------------------------------------------------- segment
if want segment; then
  head_ "segment (CardioForm)"
  rm -f "${A:?}/${PID:?}_whole_heart_segmentation.nii.gz"
  B bivbuilder-anatomy segment --force > "$A/segment_output.txt"
  grep -E "segment done|device" "$A/segment_output.txt" | tail -2
  cf=$(python "$T/cardioform_check.py" "$A" "$PID" 2>&1 | tail -1); echo "$cf"
  if [ ! -f "$A/${PID}_whole_heart_segmentation.nii.gz" ]; then
    grep -vE '^\s+File |^\s{4}' "$A/segment_output.txt" | tail -25
    labs=$(python - "$A" "$PID" <<'PY'
import sys, glob, numpy as np, SimpleITK as sitk
a, pid = sys.argv[1:]
out = []
for v in ("sax", "lax_2ch", "lax_4ch"):
    f = glob.glob(f"{a}/{pid}_2D_seg_{v}.nii.gz")
    lab = sorted(int(x) for x in np.unique(sitk.GetArrayFromImage(sitk.ReadImage(f[0]))) if x) if f else "none"
    out.append(f"{v} labels {lab}")
print("; ".join(out))
PY
)
    echo "2D segmentations: $labs"
    why=""; grep -q "plane_geom\[3\]" "$A/segment_output.txt" && why=" (CardioForm needs 4 structures in the 2CH view)"
    stop segment "CardioForm failed$why; 2D segmentations: $labs; $cf; output in $A/segment_output.txt"
  fi
  rm -f "${A:?}/${PID:?}_whole_heart_segmentation_cardioform.nii.gz"   # old gap backup
  case $cf in *"OUT OF RANGE"*) note segment "done; ${cf#cardioform volumes: }";; *) note segment "done";; esac
fi

# ----------------------------------------------------------------- labels
if want labels; then
  head_ "labels (check_lv_labels)"
  python "$T/check_lv_labels.py" -r "$ROOT" -p "$PID" 2>&1 | q; rc=${PIPESTATUS[0]}
  [ $rc -eq 2 ] && stop labels "CHECK BY EYE: see $A/check_lv_labels.png, then: check_lv_labels.py -r ROOT -p PID --bp <blood-pool label>; continue with --from labels"
  [ $rc -eq 4 ] && stop labels "patient anatomy_labels.yaml disagrees with the check"
  [ $rc -eq 0 ] || stop labels "check_lv_labels exit $rc"
  note labels "ok"
fi

# ------------------------------------------------------------------- gaps
if want gaps; then
  # never go on with LV labels that were not decided (the project default may be swapped)
  grep "^labels:" "$A/pipeline_summary.txt" 2>/dev/null | tail -1 | grep -q STOP &&
    stop gaps "the labels step stopped for a check by eye and was not resolved: run check_lv_labels.py --bp, then --from labels"
  head_ "gaps (close_chamber_gaps)"
  out=$(python "$T/close_chamber_gaps.py" -r "$ROOT" -p "$PID" 2>&1 | q); echo "$out"
  # a structure > 10 mm away cannot form a valve: same as missing (handled at the
  # valves step); recorded as a warning, worth a look later
  far=$(echo "$out" | grep "TOO FAR" | sed -E 's/^ *([a-z_]+) .*gap +([0-9.]+) mm.*/\1 \2 mm/' | tr '\n' ' ')
  if echo "$out" | grep -q "BRIDGE"; then
    python "$T/close_chamber_gaps.py" -r "$ROOT" -p "$PID" --apply 2>&1 | q | tail -2
  fi
  miss=$(echo "$out" | grep -oE "MISSING [A-Za-z_, ]+" | sed 's/; not repaired//' | tr '\n' ' ')
  note gaps "$(echo "$out" | grep -c BRIDGE) bridged; ${miss:-no missing structures}${far:+; WARNING too far (no valve): $far}"
fi

# ----------------------------------------------------------------- refine
if want refine; then
  head_ refine
  B bivbuilder-anatomy refine --force | grep -iE "skipping|remap|done" | tail -5
  rm -f "$A/${PID}_anatomy_refined_noshell.nii.gz"   # a new refine output replaces the old input of shell
  cnt=$(B bivbuilder labels refined | grep -E "^\s+(1|2|3|103|201|202|203|204):")
  echo "$cnt"
  echo "$cnt" | grep -qE "^\s+(201|202|203|204):" || stop refine "no valve at all in the refined seg"
  note refine "valves: $(echo "$cnt" | grep -oE '^\s+20[1-4]' | tr -d ' ' | tr '\n' ' ')"
fi

# ----------------------------------------------------------------- shell
# close the wall around the pools and cut tunnels through the heart (shell_repair.py);
# the refine output is kept as <PID>_anatomy_refined_noshell.nii.gz
if want shell; then
  head_ "shell (shell_repair: pools closed, tunnels cut or capped)"
  R="$A/${PID}_anatomy_refined.nii.gz"; R0="$A/${PID}_anatomy_refined_noshell.nii.gz"
  [ -f "$R0" ] || { [ -f "$R" ] && mv "$R" "$R0"; } || stop shell "no refined segmentation: run --from refine"
  out=$(python "$T/shell_repair.py" "$R0" "$R" --sax "$A/CINE_image_SAX.nii.gz" 2>&1); echo "$out"
  [ -f "$R" ] || stop shell "shell_repair failed"
  fix=$(echo "$out" | grep '^repair:' | grep -oE "(cut|cap) \(.*" | sed 's/;.*//')
  why=$(echo "$out" | grep -oE '[0-9]+% of the channel outside the SAX stack')
  [ -n "$fix" ] && [ -n "$why" ] && fix="$fix (auto: $why)"
  outside=$(echo "$out" | grep -oE 'outside SAX stack: [0-9.]+%')
  warn=$(echo "$out" | grep -oE 'WARNING base reconstructed: [0-9]+% of the heart is outside the SAX stack')
  note shell "$(echo "$out" | grep '^after:' | grep -oE 'tunnels=[0-9-]+'); ${outside:-outside SAX stack: ?}${fix:+; $fix}${warn:+; $warn}"
fi

# ----------------------------------------------------------------- smooth
if want smooth; then
  head_ "smooth (smooth_aligned: axis-aligned, true spacing)"
  python "$T/smooth_aligned.py" -r "$ROOT" -p "$PID" --force 2>&1 | q | grep -E "aligned|believed|done|Error|Warning"
  [ -f "$A/${PID}_anatomy_smooth.nrrd" ] || stop smooth "no smooth output"
  cp "$A/${PID}_anatomy_smooth.nrrd" "$A/${PID}_anatomy_smooth_original.nrrd"
  note smooth "done"
fi

walls() {   # $1 = min wall in mm
  head_ "walls (fix_thin_walls --min-wall $1 --fin ${FIN:-1.0} + solid_topology)"
  [ -f "$A/${PID}_anatomy_smooth_original.nrrd" ] || stop walls "no ${PID}_anatomy_smooth_original.nrrd: run --from smooth"
  res=$(B bivbuilder config get smooth.smooth_resolution | tail -1 | grep -oE '[0-9.]+$')
  python "$T/fix_thin_walls.py" "$A/${PID}_anatomy_smooth_original.nrrd" "$A/${PID}_anatomy_smooth.nrrd" \
      --spacing "$res" --min-wall "$1" --fin "${FIN:-1.0}" | grep -E "before|after|total|slits|fins|cleanup"
  rm -f "${A:?}/${PID:?}_anatomy_smooth.inr"
  python "$T/solid_topology.py" "$A/${PID}_anatomy_smooth.nrrd" "$1" || return 1
  note walls "clean at min wall $1 mm"; WALL_USED=$1
}
mesh() {
  head_ "mesh + mesh_topo_check"
  B bivbuilder-anatomy mesh --force | grep -E "in-segmentation|failed|Error" | tail -2
  PINCH=""
  check_mesh && return 0
  # tiny loose pieces (<= 2 tets) at pinch vertices -> tag of the next blood pool
  local out; out=$(python "$T/fix_pinch_tets.py" "$A/heart_mesh/${PID}_heart_mesh" 2>&1); echo "$out"
  local n; n=$(echo "$out" | grep -oE "changed: .*" | grep -oE ": [0-9]+" | grep -oE "[0-9]+" | paste -sd+ | bc)
  [ -n "$n" ] && [ "$n" -gt 0 ] || return 1
  PINCH="; $n pinch tet(s) re-tagged to blood pool"
  check_mesh
}
check_mesh() {
  python "$T/mesh_topo_check.py" "$A/heart_mesh/${PID}_heart_mesh" --tags 2 103 201 202 203 204 \
      --surfaces 3 --save-defects "$A/heart_mesh/${PID}_defects.vtk"
}

# ------------------------------------------------------------ walls, mesh
WALL_USED=$MINWALL
if want walls && ! walls "$MINWALL"; then
  awk "BEGIN{exit !($MINWALL < 2.0)}" || stop walls "voxel topology not clean after fix_thin_walls (min wall $MINWALL mm)"
  echo ">>> voxel topology not clean at min wall $MINWALL mm: repeating walls at 2.0 mm"
  walls 2.0 || stop walls "voxel topology not clean even at min wall 2.0 mm"
fi
if want mesh; then
  if mesh; then
    note mesh "clean (min wall $WALL_USED mm$PINCH)"
  elif awk "BEGIN{exit !($WALL_USED < 2.0)}"; then
    echo ">>> mesh not clean at min wall $MINWALL mm: repeating walls + mesh at 2.0 mm"
    walls 2.0 || stop walls "voxel topology not clean at min wall 2.0 mm"
    mesh || stop mesh "mesh not clean even at min wall 2.0 mm; defects in $A/heart_mesh/${PID}_defects.vtk"
    note mesh "clean (min wall 2.0 mm, after retry$PINCH)"
  else
    stop mesh "mesh not clean; defects in $A/heart_mesh/${PID}_defects.vtk"
  fi
fi

# ----------------------------------------------------------------- valves
if want valves; then
  head_ "valves (missing valves -> patient mesh_labels.yaml)"
  lab=$(B bivbuilder labels mesh)
  missing=$(echo "$lab" | sed -n 's/.*in registry but not in mesh: //p' | grep -oE '\b(MV|TV|AV|PV)\b' | tr '\n' ' ')
  if [ -n "$missing" ]; then
    B bivbuilder labels mesh-override --force | head -1
    for v in $missing; do sed -i -E "s/^(  MODEL: \[.*), $v(.*\])/\1\2/" "$ROOT/$PID/mesh_labels.yaml"; done
    grep "^  MODEL:" "$ROOT/$PID/mesh_labels.yaml"
    note valves "missing: $missing(removed from MODEL in $PID/mesh_labels.yaml)"
  else
    note valves "all four present"
  fi
fi

# ------------------------------------------------------------------ model
if want model; then
  head_ "model + world + mesh_topo_check"
  B bivbuilder-anatomy model --force | grep -E "MODEL tags|model done|Error" | tail -2
  out=$(B bivbuilder-anatomy world --force); rc=$?
  echo "$out" | grep -E "in-segmentation|failed|Error"
  python "$T/mesh_topo_check.py" "$A/model/refined/${PID}_myo" --surfaces 3 || stop model "model mesh not clean"
  hit=$(echo "$out" | grep -oE "\[(heart|model)\]: [0-9]+ nodes, in-segmentation [0-9.]+% -> [0-9.]+%" | sed -E 's/: [0-9]+ nodes, in-segmentation [0-9.]+% -> / /' | tr '\n' ' ')
  { [ $rc -ne 0 ] || echo "$out" | grep -q "failed verification"; } && stop model "world check failed: $hit"
  note model "clean; world check passed: $hit"
fi

echo; echo "=== [$PID] finished steps $FROM..$TO"; echo "summary: $SUM"
