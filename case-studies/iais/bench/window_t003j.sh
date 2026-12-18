#!/bin/bash
# T003 window J (calibration of the finish receive, no prediction): W, WN, WP, 2 runs each, interleaved.
cd <repo>/case-studies/iais/bench
trap "./q4probe.sh --restore > runs/t003j-restore.log 2>&1" EXIT
row() { f=runs/q4probe-$1.log; echo "$1 $(grep -h "ids hash" $f | cut -c10-26) $(python3 t003_families.py $f | grep -E "moe_down|moe_finish" | awk "{printf \"%s %s  \", \$1, \$3}") $(grep -h "^rounds" $f | sed "s/.*verify \([0-9.]*\) ms.*/verify \1/") $(grep -ch "timed out\|what()" $f)"; }
for i in 1 2; do for a in W WN WP; do
  PROBE_ENV="B70_TP_MOE_EARLY_MAIL=$a" Q4PROBE_KEEP_DOWN=1 timeout 900 ./q4probe.sh t003j-$a-r$i iais:builder-l2b11em > /dev/null 2>&1; row t003j-$a-r$i
done; done
