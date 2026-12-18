#!/bin/bash
# T006 window K (P-038): mode 6 (default) with and without B70_T006_DOWN1=1, 3 runs each, interleaved.
cd <repo>/case-studies/iais/bench
trap "./q4probe.sh --restore > runs/t006k-restore.log 2>&1; cat runs/t006k-restore.log" EXIT
for i in 1 2 3; do for a in d1 base; do
  if [ $a = base ]; then PE=""; else PE="B70_T006_DOWN1=1"; fi
  PROBE_ENV="$PE" Q4PROBE_KEEP_DOWN=1 timeout 900 ./q4probe.sh t006k-$a-r$i iais:builder-t006f > /dev/null 2>&1
  f=runs/q4probe-t006k-$a-r$i.log
  echo "t006k-$a-r$i $(grep -h "ids hash" $f | head -1 | grep -o "ids hash [0-9a-f]*") $(grep -h "^rounds" $f | sed "s/.*verify \([0-9.]*\) ms.*/verify \1/") span $(grep -h "8-row list d0: .*span" $f | awk '{print $4}') $(grep -h "8-row list d1: .*span" $f | awk '{print $4}') err=$(grep -ch "what()" $f)"
done; done
