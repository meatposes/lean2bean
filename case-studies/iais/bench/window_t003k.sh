#!/bin/bash
# T003 window K (P-016): W, WU, WF interleaved, 5 runs each.
cd <repo>/case-studies/iais/bench
trap "./q4probe.sh --restore > runs/t003k-restore.log 2>&1" EXIT
row() { f=runs/q4probe-$1.log; echo "$1 $(grep -h "ids hash" $f | cut -c10-26) $(python3 t003_families.py $f | grep -E "moe_down|moe_finish" | awk "{printf \"%s %s  \", \$1, \$3}") $(grep -h "^rounds" $f | sed "s/.*verify \([0-9.]*\) ms.*/verify \1/") $(grep -ch "timed out\|what()" $f)"; }
for i in 1 2 3 4 5; do for a in W WU WF; do
  PROBE_ENV="B70_TP_MOE_EARLY_MAIL=$a" Q4PROBE_KEEP_DOWN=1 timeout 900 ./q4probe.sh t003k-$a-r$i iais:builder-l2b11em > /dev/null 2>&1; row t003k-$a-r$i
done; done
