#!/bin/bash
# T005 window E (P-023): side-by-side wide verify lists vs in-order, 3 runs each interleaved, then the rows profile once each.
cd <repo>/case-studies/iais/bench
IMG=${IMG:-iais:builder-l2b13}
trap "./q4probe.sh --restore > runs/t005e-restore.log 2>&1; cat runs/t005e-restore.log" EXIT
row() { f=runs/q4probe-$1.log; echo "$1 $(grep -h "ids hash" $f | head -1 | grep -o "ids hash [0-9a-f]*") $(grep -h "^rounds" $f | sed "s/.*verify \([0-9.]*\) ms.*/verify \1/") $(grep -h "d0: .*span" $f | grep -o "[0-9.]* ms span") err=$(grep -ch "timed out\|what()" $f)"; }
for i in 1 2 3; do for a in off sbs; do
  if [ $a = off ]; then PE=""; else PE="B70_SIDE_BY_SIDE=1"; fi
  PROBE_ENV="$PE" Q4PROBE_KEEP_DOWN=1 timeout 900 ./q4probe.sh t005e-$a-r$i $IMG > /dev/null 2>&1; row t005e-$a-r$i
done; done
for a in off sbs; do
  if [ $a = off ]; then PE=""; else PE="B70_SIDE_BY_SIDE=1"; fi
  PROBE_ENV="$PE" Q4PROBE_KEEP_DOWN=1 timeout 1200 ./q4probe.sh t005e-$a-rows $IMG - rows > /dev/null 2>&1
  echo "$a rows: $(grep -h "verify by rows" runs/q4probe-t005e-$a-rows.log | cut -c1-200) $(grep -h "ids hash" runs/q4probe-t005e-$a-rows.log | grep -o "ids hash [0-9a-f]*" | tr "\n" " ")"
done
