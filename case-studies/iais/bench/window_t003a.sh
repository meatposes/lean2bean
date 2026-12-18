#!/bin/bash
# T003 window A (P-010): l2b8 baseline vs l2b9diag (no out_proj payload), interleaved, 5 each. iais-serve restored after.
cd <repo>/case-studies/iais/bench
trap './q4probe.sh --restore > runs/t003a-restore.log 2>&1' EXIT
for i in 1 2 3 4 5; do
  Q4PROBE_KEEP_DOWN=1 ./q4probe.sh t003a-base-r$i iais:builder-l2b8 > /dev/null 2>&1
  Q4PROBE_KEEP_DOWN=1 ./q4probe.sh t003a-nodata-r$i iais:builder-l2b9diag > /dev/null 2>&1
  echo "pair $i done $(date -u +%T)"
done
