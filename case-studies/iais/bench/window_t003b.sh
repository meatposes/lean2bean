#!/bin/bash
# T003 window B (P-011): no-wait on l2b8 vs no-wait + no-send on l2b9diag, interleaved, 5 each. iais-serve restored after.
cd <repo>/case-studies/iais/bench
trap './q4probe.sh --restore > runs/t003b-restore.log 2>&1' EXIT
for i in 1 2 3 4 5; do
  PROBE_ENV="B70_TP_MAIL_NOWAIT=1" Q4PROBE_KEEP_DOWN=1 ./q4probe.sh t003b-nowait-r$i iais:builder-l2b8 > /dev/null 2>&1
  PROBE_ENV="B70_TP_MAIL_NOWAIT=1" Q4PROBE_KEEP_DOWN=1 ./q4probe.sh t003b-nosend-r$i iais:builder-l2b9diag > /dev/null 2>&1
  echo "pair $i done $(date -u +%T)"
done
