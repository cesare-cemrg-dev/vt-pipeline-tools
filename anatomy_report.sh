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
  stop=$(grep -E ": STOP:" "$f" | tail -1)
  # a later successful run of the same step clears an earlier stop
  if [ -n "$stop" ]; then
    step=${stop%%:*}
    [ "$(grep "^$step:" "$f" | tail -1 | grep -c STOP)" = 1 ] || stop=""
  fi
  if [ -n "$stop" ]; then status="STOP@${stop%%:*}"
  elif grep -q "^model: clean" "$f"; then status="done"
  else status="partial"; fi
  flip=$(last flip | grep -oE 'true|false')
  miss=$(last valves | grep -oE '\b(MV|TV|AV|PV)\b' | tr '\n' ',' | sed 's/,$//')
  wall=$(last mesh | grep -oE '[0-9.]+ mm' | head -1 | tr -d ' mm')
  world=$(last model | grep -oE '\[heart\] [0-9.]+% \[model\] [0-9.]+%' | sed 's/\[heart\] /h /; s/ \[model\] / m /')
  warn=$(last gaps | grep -oE 'WARNING.*' | sed 's/ *$//')
  printf '%-12s %-12s %-6s %-10s %-5s %-18s %s\n' "$pid" "$status" "${flip:--}" "${miss:--}" "${wall:--}" "${world:--}" "${stop:+${stop#*STOP: }}${warn}"
done
