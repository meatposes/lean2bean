#!/bin/bash
# T003 window E (P-014): l2b11em default vs B70_TP_MOE_EARLY_MAIL=1, interleaved, 5 each. iais-serve restored after.
cd <repo>/case-studies/iais/bench
trap "./q4probe.sh --restore > runs/t003e-restore.log 2>&1" EXIT
for i in 1 2 3 4 5; do
  Q4PROBE_KEEP_DOWN=1 ./q4probe.sh t003e-base-r$i iais:builder-l2b11em > /dev/null 2>&1
  PROBE_ENV="B70_TP_MOE_EARLY_MAIL=1" Q4PROBE_KEEP_DOWN=1 ./q4probe.sh t003e-em-r$i iais:builder-l2b11em > /dev/null 2>&1
  echo "pair $i done $(date -u +%T) $(grep -h "ids hash" runs/q4probe-t003e-em-r$i.log | cut -c1-26) $(grep -ch "timed out\|FAIL\|error" runs/q4probe-t003e-em-r$i.log)"
done
