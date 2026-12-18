#!/bin/bash
# T003 window I (P-015): l2b11em default vs B70_TP_MOE_EARLY_MAIL=W, a smoke run first, then 5 each interleaved.
cd <repo>/case-studies/iais/bench
trap "./q4probe.sh --restore > runs/t003i-restore.log 2>&1" EXIT
row() { f=runs/q4probe-$1.log; echo "$1 $(grep -h "ids hash" $f | cut -c10-26) $(python3 t003_families.py $f | grep -E "moe_down|moe_finish" | awk "{printf \"%s %s  \", \$1, \$3}") $(grep -h "^rounds" $f | sed "s/.*verify \([0-9.]*\) ms.*; \([0-9.]*\) ids a round.*/verify \1 ids \2/") $(grep -ch "timed out\|what()" $f)"; }
PROBE_ENV="B70_TP_MOE_EARLY_MAIL=W" Q4PROBE_KEEP_DOWN=1 timeout 900 ./q4probe.sh t003i-smoke iais:builder-l2b11em > /dev/null 2>&1
row t003i-smoke
grep -q 125e9c7f0b5cb360 runs/q4probe-t003i-smoke.log || { echo "SMOKE FAILED: hash differs or no result; stopping"; exit 1; }
for i in 1 2 3 4 5; do
  Q4PROBE_KEEP_DOWN=1 ./q4probe.sh t003i-base-r$i iais:builder-l2b11em > /dev/null 2>&1; row t003i-base-r$i
  PROBE_ENV="B70_TP_MOE_EARLY_MAIL=W" Q4PROBE_KEEP_DOWN=1 ./q4probe.sh t003i-w-r$i iais:builder-l2b11em > /dev/null 2>&1; row t003i-w-r$i
done
