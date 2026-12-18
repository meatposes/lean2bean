#!/bin/bash
# T005 window C (P-021, A-024): early-mail arms W / WL / WR / WT against the plain list, 2 runs each, interleaved.
cd <repo>/case-studies/iais/bench
trap "./q4probe.sh --restore > runs/t005c-restore.log 2>&1; cat runs/t005c-restore.log" EXIT
row() { f=runs/q4probe-$1.log; echo "$1 $(grep -h "ids hash" $f | head -1 | grep -o "ids hash [0-9a-f]*") $(python3 t003_families.py $f | grep -E "moe_down|moe_finish" | awk "{printf \"%s %s  \", \$1, \$3}") $(grep -h "^rounds" $f | sed "s/.*verify \([0-9.]*\) ms.*/verify \1/") $(grep -h "d0: .*span" $f | grep -o "[0-9.]* ms span") err=$(grep -ch "timed out\|what()" $f)"; }
for i in 1 2; do for a in off W WL WR WT; do
  if [ $a = off ]; then PE=""; else PE="B70_TP_MOE_EARLY_MAIL=$a"; fi
  PROBE_ENV="$PE" Q4PROBE_KEEP_DOWN=1 timeout 900 ./q4probe.sh t005c-$a-r$i iais:builder-l2b12 > /dev/null 2>&1; row t005c-$a-r$i
done; done
