#!/bin/bash
# T003 window G (calibration, no prediction): the election arms on l2b11em @ 0034efd4, 2 runs each, interleaved.
cd <repo>/case-studies/iais/bench
trap "./q4probe.sh --restore > runs/t003g-restore.log 2>&1" EXIT
for i in 1 2; do
  for a in base R F X FA; do
    if [ $a = base ]; then E=""; else E="B70_TP_MOE_EARLY_MAIL=$a"; fi
    PROBE_ENV="$E" Q4PROBE_KEEP_DOWN=1 ./q4probe.sh t003g-$a-r$i iais:builder-l2b11em > /dev/null 2>&1
    f=runs/q4probe-t003g-$a-r$i.log
    echo "$a r$i $(grep -h "ids hash" $f | cut -c10-26) $(python3 t003_families.py $f | grep -E "moe_down|moe_finish" | awk "{printf \"%s %s  \", \$1, \$3}") $(grep -h "^rounds" $f | sed "s/.*verify \([0-9.]*\) ms.*/verify \1/")"
  done
done
