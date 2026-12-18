#!/bin/bash
# T006 window H (P-035): B70_T006_PAD=6 / 3 / off, 3 runs each, interleaved.
cd <repo>/case-studies/iais/bench
trap "./q4probe.sh --restore > runs/t006h-restore.log 2>&1; cat runs/t006h-restore.log" EXIT
for i in 1 2 3; do for a in 6 3 off; do
  if [ $a = off ]; then PE=""; else PE="B70_T006_PAD=$a"; fi
  PROBE_ENV="$PE" Q4PROBE_KEEP_DOWN=1 timeout 900 ./q4probe.sh t006h-$a-r$i iais:builder-t006e > /dev/null 2>&1
  f=runs/q4probe-t006h-$a-r$i.log
  echo "t006h-$a-r$i $(grep -h "ids hash" $f | head -1 | grep -o "ids hash [0-9a-f]*") $(grep -h "^rounds" $f | sed "s/.*verify \([0-9.]*\) ms.*/verify \1/") err=$(grep -ch "what()" $f)"
done; done
