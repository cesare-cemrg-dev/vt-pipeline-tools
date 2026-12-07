#!/usr/bin/env bash
# Copy one finished patient folder to a remote store, check the copy, then
# free the local disk (keeps only the pipeline log and summary, for the report).
#
# Usage: sync_case.sh ROOT PID DEST [--keep]
#   DEST    user@host:/path  (the patient lands in DEST/<PID>/; ROOT's
#           config.yaml and config/ are copied to DEST/ too)
#   --keep  copy and check, but do not delete locally
set -uo pipefail
ROOT=${1:?}; PID=${2:?}; DEST=${3:?}; KEEP=${4:-}
HOST=${DEST%%:*}; RPATH=${DEST#*:}
[ -d "$ROOT/$PID" ] || { echo "sync $PID: nothing at $ROOT/$PID"; exit 1; }
ssh -o BatchMode=yes "$HOST" "mkdir -p '$RPATH'" || { echo "sync $PID: cannot reach $HOST"; exit 1; }
rsync -a "$ROOT/config.yaml" "$ROOT/config" "$DEST/" || exit 1
rsync -a "$ROOT/$PID" "$DEST/" || { echo "sync $PID: rsync failed"; exit 1; }
[ -f "$ROOT/batch_logs/$PID.txt" ] && rsync -a "$ROOT/batch_logs/$PID.txt" "$DEST/batch_logs/" 2>/dev/null
# check: a checksum dry run must list no file to transfer
diff=$(rsync -anc --out-format='%n' "$ROOT/$PID" "$DEST/" | grep -v '/$')
[ -z "$diff" ] || { echo "sync $PID: copy differs, NOT deleting: $diff"; exit 1; }
size=$(du -sh "$ROOT/$PID" | cut -f1)
if [ "$KEEP" != "--keep" ]; then
  find "${ROOT:?}/${PID:?}" -type f ! -name pipeline_summary.txt ! -name pipeline_log.txt -delete
  find "${ROOT:?}/${PID:?}" -type d -empty -delete
fi
echo "sync $PID: $size copied to $DEST/$PID and checked${KEEP:+ (kept locally)}"
