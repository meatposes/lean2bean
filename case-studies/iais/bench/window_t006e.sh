#!/bin/bash
# T006 window E (P-032): B70_T006_PAD off / 1 (empty launch) / 2 (input read) before each wide combine, 2 runs each.
cd <repo>/case-studies/iais/bench
trap "./q4probe.sh --restore > runs/t006e-restore.log 2>&1; cat runs/t006e-restore.log" EXIT
for i in 1 2; do for a in 1 2 off; do
  if [ $a = off ]; then PE=""; else PE="B70_T006_PAD=$a"; fi
  PROBE_ENV="$PE" Q4PROBE_KEEP_DOWN=1 timeout 900 ./q4probe.sh t006e-$a-r$i iais:builder-t006b > /dev/null 2>&1
  echo "t006e-$a-r$i $(grep -h "ids hash" runs/q4probe-t006e-$a-r$i.log | head -1 | grep -o "ids hash [0-9a-f]*") $(grep -h "^rounds" runs/q4probe-t006e-$a-r$i.log | sed "s/.*verify \([0-9.]*\) ms.*/verify \1/")"
done; done
