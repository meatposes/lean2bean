#!/bin/bash
# T003 window C (P-012): l2b8 default vs B70_TP_MAIL_BF16=1, interleaved, 5 each. iais-serve restored after.
cd <repo>/case-studies/iais/bench
trap './q4probe.sh --restore > runs/t003c-restore.log 2>&1' EXIT
for i in 1 2 3 4 5; do
  Q4PROBE_KEEP_DOWN=1 ./q4probe.sh t003c-base-r$i iais:builder-l2b8 > /dev/null 2>&1
  PROBE_ENV="B70_TP_MAIL_BF16=1" Q4PROBE_KEEP_DOWN=1 ./q4probe.sh t003c-mb-r$i iais:builder-l2b8 > /dev/null 2>&1
  echo "pair $i done $(date -u +%T)"
done
