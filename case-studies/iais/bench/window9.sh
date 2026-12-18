#!/bin/bash
cd <repo>/case-studies/iais/bench
export Q4PROBE_KEEP_DOWN=1
T="B70_TP_SUBMIT_TRACE=1"
for r in 1 2; do
  PROBE_ENV="$T" ./q4probe.sh w9-base-r$r iais:builder-l2b6 - --launches
  PROBE_ENV="$T" QOS_US=20 ./q4probe.sh w9-qos-r$r iais:builder-l2b6 - --launches
  PROBE_ENV="$T B70_SIDE_SPIN_US=20000 B70_FENCE_SPIN=1" ./q4probe.sh w9-spin20f-r$r iais:builder-l2b6 - --launches
  PROBE_ENV="$T B70_SIDE_SPIN_US=20000" ./q4probe.sh w9-spin20-r$r iais:builder-l2b6 - --launches
done
./q4probe.sh --restore
