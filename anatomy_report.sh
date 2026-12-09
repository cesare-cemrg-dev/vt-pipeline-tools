#!/usr/bin/env bash
# One line per patient from <ROOT>/<PID>/anatomy/pipeline_summary.txt:
# last step reached, stop reason (if any), flip, missing structures, min wall,
# world check.  Usage: anatomy_report.sh ROOT
ROOT=${1:?usage: anatomy_report.sh ROOT}
printf '%-12s %-12s %-6s %-10s %-5s %-18s %s\n' PID status flip missing wall world 'stop reason / warning'
for f in "$ROOT"/*/anatomy/pipeline_summary.txt; do
  [ -f "$f" ] || continue
  pid=$(basename "$(dirname "$(dirname "$f")")")
  last() { grep "^$1:" "$f" | tail -1 | cut -d: -f2- | sed 's/^ //'; }
  # a stop counts only if it is the last line (a later step ran after the fix)
  stop=$(tail -1 "$f" | grep -E ": STOP:")
  if [ -n "$stop" ]; then status="STOP@${stop%%:*}"
  elif grep -q "^model: clean" "$f"; then status="done"
  else status="partial"; fi
  flip=$(last flip | grep -oE 'flip_sax (true|false) \(' | cut -d' ' -f2)
  miss=$(last valves | grep -oE '\b(MV|TV|AV|PV)\b' | tr '\n' ',' | sed 's/,$//')
  wall=$(last mesh | grep -oE '[0-9.]+ mm' | head -1 | tr -d ' mm')
  world=$(last model | grep -oE '\[heart\] [0-9.]+% \[model\] [0-9.]+%' | sed 's/\[heart\] /h /; s/ \[model\] / m /')
  warn=$(last gaps | grep -oE 'WARNING.*' | sed 's/ *$//')
  base=$(last shell | grep -oE 'base reconstructed: [0-9]+%' | sed 's/: / /')
  [ -n "$base" ] && warn="${base} outside SAX${warn:+; $warn}"
  printf '%-12s %-12s %-6s %-10s %-5s %-18s %s\n' "$pid" "$status" "${flip:--}" "${miss:--}" "${wall:--}" "${world:--}" "${stop:+${stop#*STOP: }}${warn}"
done
