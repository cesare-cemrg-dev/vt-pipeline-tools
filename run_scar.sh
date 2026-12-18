#!/usr/bin/env bash
# Arm 2 (scar from LGE) of cemrg-bivbuilder for one patient whose arm 1
# (anatomy) is finished, either stored on the server (server mode) or in
# ROOT/<PID> (local mode, --lge-file).
#
# Usage: run_scar.sh -r ROOT -p PID [--lge REL | --lge-file FILE] [--from STEP] [--to STEP] [--keep]
#
#   ROOT    local work folder with config.yaml (see "Config" below)
#   --keep  sync step copies the results back but keeps the local folder
#   --lge   LGE series to use instead of the session plan's, relative to
#           SERVER_SRC (e.g. <PID>/<PID>-<SESSION>/SAX/raw/<file>.nii.gz)
#   --lge-file  LOCAL MODE: no server at all. The LGE is this local file, arm 1
#           must be in ROOT/<PID>, and the run ends after lvonly (no sync; the
#           results stay in ROOT/<PID>).
#
# Steps: stage flip segment shift align mask prepare train apply unshift zero lvonly sync
#   stage    copy the patient from SERVER_RUNS (no heart_mesh, no smooth images)
#            and the scanner LGE named in the session plan from SERVER_SRC;
#            local mode: copy --lge-file to ROOT/lge_src only
#   flip     check_lge_flip.py: header rule (flip_lge = flip_sax when LGE and
#            SAX slices are parallel and in the same order) + picture check.
#            Goes on with the header rule when the picture agrees or is
#            undecided; stops for an eye check when the rule does not apply
#            or a clear picture disagrees
#   segment  VentriScar on the scanner LGE (flip_lge false while it runs); then
#            ring_check.py: stop if its LV ring is > RING_MAX (1.3) x the cine LV
#   shift    lge_offset.py shift (PSIR safe), then flip_lge from the flip step
#   mask     always without the blood pool (tested 2026-12-09: with it, the
#            blood can set the intensity maximum and compress the wall values)
#   unshift  raw_lge back to scanner units, before zero
#   lvonly   lvonly.py: scar/<PID>_myo_scar_lge_masked_lvonly.vtk = the lge
#            _lvfield.vtk with only elemTag 1 (LV) and 2 (RV); valve elements
#            (tags 3-6) removed (same as ParaView Threshold on elemTag 1..2)
#   sync     lge/, scar/, subject.yaml, the aligned mesh and the logs go back to
#            SERVER_RUNS/<PID>/; then the local folder is deleted
#
# Config (ROOT/config.yaml): cardioscar_dir = a local cardioscar env with
# --deterministic, cardioscar.deterministic = true (repeatable GPU runs).
# The script stops when either is missing.
#
# Stops (exit 1) when something needs a look, and says why; fix it and go on
# with --from STEP. Log: <ROOT>/<PID>/scar/pipeline_log.txt, summary
# <ROOT>/<PID>/scar/pipeline_summary.txt.
set -uo pipefail

ENV_BIN="${BIVBUILDER_ENV:-/home/cc14/Libraries/anaconda3/envs/cemrg-bivbuilder}/bin"
[ -x "$ENV_BIN/bivbuilder" ] && export PATH="$ENV_BIN:$PATH"
command -v bivbuilder >/dev/null || { echo "bivbuilder not found: set BIVBUILDER_ENV"; exit 2; }

SERVER=${SCAR_SERVER:-ccorrad1@bioeng408-srv.dept.ic.ac.uk}
PROJ=/data/cemrg-repo/2026/Corrado_Cesare/vt-scar-project
SERVER_RUNS=${SCAR_SERVER_RUNS:-$PROJ/pipeline_runs/anatomy_2026-12-07}
SERVER_SRC=${SCAR_SERVER_SRC:-$PROJ/complete/01_data_stanford}
PLAN=session_plan_2026-12-08.csv          # in SERVER_RUNS

STEPS=(stage flip segment shift align mask prepare train apply unshift zero lvonly sync)
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=""; PID=""; FROM=stage; TO=""; KEEP=""; LGE_REL=""; LGE_FILE=""
while [ $# -gt 0 ]; do
  case $1 in
    -r) ROOT=$2; shift 2;;
    -p) PID=$2; shift 2;;
    --from) FROM=$2; shift 2;;
    --to) TO=$2; shift 2;;
    --keep) KEEP=--keep; shift;;
    --lge) LGE_REL=$2; shift 2;;
    --lge-file) LGE_FILE=$(realpath "$2"); shift 2;;
    -h|--help) sed -n '2,36p' "$0"; exit 0;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
[ -n "$ROOT" ] && [ -n "$PID" ] || { echo "need -r ROOT -p PID"; exit 2; }
[ -n "$LGE_FILE" ] && [ -n "$LGE_REL" ] && { echo "use --lge or --lge-file, not both"; exit 2; }
ROOT=$(cd "$ROOT" && pwd)
# Local-only root (file ROOT/LOCAL_ONLY, made by run_local_batch.sh): nothing is
# read from or copied to the server, also when a stopped case is resumed.
if [ -e "$ROOT/LOCAL_ONLY" ]; then
  [ -z "$LGE_REL" ] || { echo "ROOT is local only (LOCAL_ONLY): use --lge-file, not --lge"; exit 2; }
  [ -n "$LGE_FILE" ] || LGE_FILE="$ROOT/lge_src/${PID}_lge_scanner.nii.gz"
fi
[ -n "$TO" ] || { [ -n "$LGE_FILE" ] && TO=lvonly || TO=sync; }
D="$ROOT/$PID"; S="$D/scar"; mkdir -p "$S"
LOG="$S/pipeline_log.txt"; SUM="$S/pipeline_summary.txt"
SCANNER="$ROOT/lge_src/${PID}_lge_scanner.nii.gz"
exec > >(tee -a "$LOG") 2>&1

idx() { local i; for i in "${!STEPS[@]}"; do [ "${STEPS[$i]}" = "$1" ] && echo "$i"; done; }
I_FROM=$(idx "$FROM"); I_TO=$(idx "$TO")
[ -n "$I_FROM" ] && [ -n "$I_TO" ] || { echo "unknown step; steps: ${STEPS[*]}"; exit 2; }
want() { local i; i=$(idx "$1"); [ "$i" -ge "$I_FROM" ] && [ "$i" -le "$I_TO" ]; }
q() { grep -v '^\[cemrg_bivbuilder.config\]'; }
B() { "$@" -r "$ROOT" -p "$PID" 2>&1 | q; return "${PIPESTATUS[0]}"; }
note() { echo "$1: $2" >> "$SUM"; echo ">>> $1: $2"; }
stop() { note "$1" "STOP: $2"; echo "!!! [$PID] stopped at '$1': $2"; echo "    fix it, then: $0 -r $ROOT -p $PID${LGE_FILE:+ --lge-file \"$LGE_FILE\"} --from $1"; exit 1; }
head_() { echo; echo "=== [$PID] $1   $(date '+%F %T')"; }
setflip() { sed -i -E "s/^flip_lge: .*/flip_lge: $1/" "$D/subject.yaml"; grep -q "^flip_lge: $1" "$D/subject.yaml" || echo "flip_lge: $1" >> "$D/subject.yaml"; }
cfg() { bivbuilder config get "$1" -r "$ROOT" 2>/dev/null | q | tail -1 | awk '{print $NF}'; }

echo; echo "################ $PID  scar run $(date '+%F %T')  steps $FROM..$TO"

# the arm needs the deterministic local cardioscar (see header)
[ "$(cfg cardioscar.deterministic)" = "True" ] || [ "$(cfg cardioscar.deterministic)" = "true" ] ||
  stop "$FROM" "config: set cardioscar.deterministic true (bivbuilder config set cardioscar.deterministic true -r ROOT)"
[ -x "$(cfg cardioscar_dir)/cardioscar" ] ||
  stop "$FROM" "config: cardioscar_dir does not hold a cardioscar binary"

# ------------------------------------------------------------------ stage
if want stage && [ -n "$LGE_FILE" ]; then
  head_ "stage (local: $LGE_FILE)"
  [ -f "$D/anatomy/model/refined/${PID}_myo_world.vtk" ] || stop stage "no arm 1 result in $D (anatomy/model/refined/${PID}_myo_world.vtk): run run_anatomy.sh first"
  [ -f "$LGE_FILE" ] || stop stage "no LGE file $LGE_FILE"
  mkdir -p "$ROOT/lge_src" "$D/lge"
  [ "$LGE_FILE" = "$(realpath -m "$SCANNER")" ] || cp "$LGE_FILE" "$SCANNER" || stop stage "cannot copy $LGE_FILE"
  cp "$SCANNER" "$D/lge/${PID}_lge.nii.gz"
  note stage "LGE $(basename "$LGE_FILE") (local)"
elif want stage; then
  head_ "stage (from $SERVER)"
  rsync -a --exclude 'anatomy/heart_mesh/' --exclude '*.inr' --exclude '*_anatomy_smooth*.nrrd' \
        --exclude 'scar/pipeline_*' "$SERVER:$SERVER_RUNS/$PID/" "$D/" || stop stage "cannot copy $PID from the server"
  rel=$LGE_REL
  [ -n "$rel" ] || rel=$(ssh -o BatchMode=yes "$SERVER" "python3 -c \"
import csv,sys
for r in csv.DictReader(open('$SERVER_RUNS/$PLAN')):
    if r['subject_id']=='$PID': print(r['lge'])\"")
  [ -n "$rel" ] || stop stage "no LGE for $PID in $PLAN"
  mkdir -p "$ROOT/lge_src" "$D/lge"
  rsync -a "$SERVER:$SERVER_SRC/$rel" "$SCANNER" || stop stage "cannot copy the LGE $rel"
  cp "$SCANNER" "$D/lge/${PID}_lge.nii.gz"
  note stage "LGE $(basename "$rel")${LGE_REL:+ (--lge, not the session plan)}"
fi

# ------------------------------------------------------------------- flip
if want flip; then
  head_ "flip (check_lge_flip)"
  cp "$SCANNER" "$D/lge/${PID}_lge.nii.gz"         # the check reads the scanner image
  out=$(python "$T/check_lge_flip.py" "$D" "$S/check_lge_flip.png" 2>&1); echo "$out"
  sug=$(echo "$out" | sed -n 's/^-> suggested flip_lge: //p')
  rule=$(echo "$out" | sed -n 's/^-> header rule flip_lge: //p')
  sc=$(echo "$out" | grep -oE "contrast = +[-0-9.na]+" | awk '{print $NF}' | paste -sd/)
  [ -n "$sug" ] && [ -n "$rule" ] || stop flip "check_lge_flip failed"
  # picture check clear: contrast gap >= 0.10 and the larger contrast >= 0.20
  clear=$(echo "$sc" | awk -F/ '{d=$1-$2; if (d<0) d=-d; m=($1>$2)?$1:$2; print (d>=0.10 && m>=0.20) ? 1 : 0}')
  eye="look at $S/check_lge_flip.png, then write flip_lge_decided: true|false into $D/subject.yaml and go on with --from segment"
  if [ "$rule" = none ]; then
    stop flip "CHECK BY EYE: header rule does not apply ($(echo "$out" | sed -n 's/^header: //p')); picture suggests $sug (contrast False/True $sc); $eye"
  elif [ "$clear" = 1 ] && [ "$sug" != "$rule" ]; then
    stop flip "CHECK BY EYE: picture ($sug, contrast False/True $sc) and header rule ($rule) disagree; $eye"
  fi
  dec=$(echo "$rule" | tr 'A-Z' 'a-z')
  sed -i '/^flip_lge_decided:/d' "$D/subject.yaml"; echo "flip_lge_decided: $dec" >> "$D/subject.yaml"
  if [ "$clear" = 1 ]; then how="picture and header rule agree"; else how="header rule; picture undecided"; fi
  note flip "flip_lge $dec ($how; contrast False/True $sc)"
fi

# ---------------------------------------------------------------- segment
if want segment; then
  head_ "segment (VentriScar, on the scanner LGE)"
  cp "$SCANNER" "$D/lge/${PID}_lge.nii.gz"
  setflip false
  rm -f "$D/lge/${PID}_lge_seg.nii.gz"   # a seg copied by stage must not pass the check
  B bivbuilder-scar segment --force > "$D/scar/segment_output.txt"; rc=$?
  tail -3 "$D/scar/segment_output.txt"
  [ "$rc" -eq 0 ] || stop segment "VentriScar failed, exit $rc (see $D/scar/segment_output.txt)"
  [ -f "$D/lge/${PID}_lge_seg.nii.gz" ] || stop segment "no ${PID}_lge_seg.nii.gz"
  note segment "done"
  # VentriScar LV ring vs CardioForm's on the cine (0331f: 1.71, normal 0.9-1.15).
  # RING_MAX=0 skips it, e.g. after a check by eye.
  if [ "${RING_MAX:-1.3}" != 0 ] && [ -f "$D/anatomy/${PID}_2D_seg_sax.nii.gz" ]; then
    out=$(python "$T/ring_check.py" "$D/lge/${PID}_lge_seg.nii.gz" "$D/anatomy/${PID}_2D_seg_sax.nii.gz" --max "${RING_MAX:-1.3}"); rc=$?
    note ring "${out#ring: }"
    [ "$rc" -eq 3 ] && stop segment "CHECK BY EYE: VentriScar LV ring much larger than the cine LV ($out); if it is fine: RING_MAX=0 $0 -r $ROOT -p $PID --from segment"
    [ "$rc" -eq 0 ] || stop segment "ring_check.py failed (exit $rc)"
  fi
fi

# ------------------------------------------------------------------ shift
if want shift; then
  head_ "shift (lge_offset) + flip_lge"
  python "$T/lge_offset.py" shift --force "$SCANNER" "$D" || stop shift "lge_offset shift failed"
  f=$(sed -n 's/^flip_lge_decided: //p' "$D/subject.yaml")
  [ -n "$f" ] || stop shift "no flip_lge_decided in subject.yaml: run --from flip"
  setflip "$f"
  note shift "offset $(python -c "import json;print(json.load(open('$D/lge/${PID}_lge_offset.json'))['offset'])"); flip_lge $f"
fi

# ------------------------------------------------------------- align..zero
run() {   # step, command...
  local st=$1; shift
  head_ "$st"
  B "$@"; local rc=$?
  [ "$rc" -eq 0 ] || stop "$st" "bivbuilder-scar $st exit $rc (see $LOG)"
}
if want align; then
  # re-measure (a rerun may have a new seg); remove an old aligned mesh first:
  # when align keeps the untranslated mesh it does not delete it, and the next
  # steps would use it
  rm -f "$D/anatomy/model/refined/${PID}_myo_world_aligned.vtk"
  run align bivbuilder-scar align --force
  note align "$(grep -oE 'containment [0-9.]+%[^,]*|after translation: [0-9.]+%.*' "$LOG" | tail -2 | paste -sd' ')"
fi
if want mask; then
  run mask bivbuilder-scar mask --force --no-include-bloodpool
  note mask "no blood pool"
fi
if want prepare; then
  run prepare bivbuilder-scar prepare --arm both --force
  note prepare "$(grep -oE 'retained [0-9]+ nodes of [0-9]+ \([0-9.]+%\)' "$LOG" | tail -1)"
fi
if want train; then
  t0=$(date +%s)
  run train bivbuilder-scar train --arm both --force
  grep -q '"deterministic": true' "$S/${PID}_scar_run.json" || stop train "run record does not say deterministic"
  note train "lge and seg, deterministic GPU, $(( ($(date +%s) - t0) / 60 )) min"
fi
if want apply; then
  run apply bivbuilder-scar apply --arm both --force
  out=$(python "$T/field_check.py" "$D" 2>&1); rc=$?; echo "$out"
  [ $rc -eq 0 ] || stop apply "field_check: $(echo "$out" | tr '\n' ';')"
  note apply "done; $(echo "$out" | paste -sd ';')"
fi
if want unshift; then
  head_ unshift
  python "$T/lge_offset.py" unshift "$D" || stop unshift "lge_offset unshift failed"
  note unshift "done"
fi
if want zero; then
  run zero bivbuilder-scar zero --arm both --force
  note zero "done"
fi
if want lvonly; then
  head_ "lvonly (valve elements removed, lge result)"
  out=$(python "$T/lvonly.py" "$D" --force 2>&1); echo "$out"
  [ -f "$S/${PID}_myo_scar_lge_masked_lvonly.vtk" ] || stop lvonly "lvonly.py failed"
  note lvonly "$(echo "$out" | grep -oE 'kept [0-9]+/[0-9]+ elements.*removed tags [^-]*' | sed 's/ *$//')"
fi

# ------------------------------------------------------------------- sync
if want sync && [ -n "$LGE_FILE" ]; then
  stop sync "local mode (--lge-file) has no sync: the results stay in $D"
fi
if want sync; then
  head_ "sync (to $SERVER:$SERVER_RUNS/$PID)"
  files=(lge scar subject.yaml)
  for f in anatomy/model/refined/${PID}_myo_world_aligned.vtk; do [ -f "$D/$f" ] && files+=("$f"); done
  (cd "$D" && rsync -aR "${files[@]}" "$SERVER:$SERVER_RUNS/$PID/") || stop sync "rsync failed"
  diff=$(cd "$D" && rsync -anRc --out-format='%n' "${files[@]}" "$SERVER:$SERVER_RUNS/$PID/" | grep -v '/$')
  [ -z "$diff" ] || stop sync "copy differs: $diff"
  rsync -a "$ROOT/config.yaml" "$SERVER:$SERVER_RUNS/config_scar.yaml"
  note sync "lge/ scar/ subject.yaml aligned mesh -> server"
  rsync -a "$SUM" "$LOG" "$SERVER:$SERVER_RUNS/$PID/scar/" 2>/dev/null
  if [ -z "$KEEP" ]; then
    mkdir -p "$ROOT/logs"; cp "$SUM" "$ROOT/logs/${PID}_summary.txt"; cp "$LOG" "$ROOT/logs/${PID}_log.txt"
    rm -rf "${D:?}" "${SCANNER:?}"
    echo "local $PID deleted (logs in $ROOT/logs)"
  fi
fi

echo; echo "=== [$PID] finished steps $FROM..$TO"
