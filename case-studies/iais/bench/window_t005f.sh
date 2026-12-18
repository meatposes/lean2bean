#!/bin/bash
# T005 window F (P-025): B70_SIDE_BY_SIDE=1 vs all; default rounds twice each (plain step, 8-row verify), then rows once each.
cd <repo>/case-studies/iais/bench
IMG=iais:builder-l2b14
trap "./q4probe.sh --restore > runs/t005f-restore.log 2>&1; cat runs/t005f-restore.log" EXIT
for i in 1 2; do for a in 1 all; do
  PROBE_ENV="B70_SIDE_BY_SIDE=$a" Q4PROBE_KEEP_DOWN=1 timeout 900 ./q4probe.sh t005f-$a-r$i $IMG > /dev/null 2>&1
  f=runs/q4probe-t005f-$a-r$i.log
  echo "$a r$i $(grep -h "^plain:" $f | cut -c1-60) | $(grep -h "^rounds" $f | sed "s/.*verify \([0-9.]*\) ms.*/verify \1/") $(grep -h "ids hash" $f | head -2 | grep -o "ids hash [0-9a-f]*" | tr "\n" " ") err=$(grep -ch "timed out\|what()" $f)"
done; done
for a in 1 all; do
  PROBE_ENV="B70_SIDE_BY_SIDE=$a" Q4PROBE_KEEP_DOWN=1 timeout 1200 ./q4probe.sh t005f-$a-rows $IMG - rows > /dev/null 2>&1
  f=runs/q4probe-t005f-$a-rows.log
  echo "$a rows: $(grep -h "verify by rows" $f | cut -c38-200) $(grep -h "ids hash" $f | grep -o "ids hash [0-9a-f]*" | md5sum | cut -c1-8) err=$(grep -ch "timed out\|what()" $f)"
done
