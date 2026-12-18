#!/bin/bash
cd <repo>/case-studies/iais/bench
export Q4PROBE_KEEP_DOWN=1
T="B70_TP_SUBMIT_TRACE=1"
F="B70_FENCE_SPIN=1 B70_SIDE_SPIN_US=2000"
for r in 1 2; do
  PROBE_ENV="$T" ./q4probe.sh w8-base-r$r iais:builder-l2b6 - --launches
  PROBE_ENV="$T" QOS_US=20 ./q4probe.sh w8-qos-r$r iais:builder-l2b6 - --launches
  PROBE_ENV="$T $F" ./q4probe.sh w8-fspin-r$r iais:builder-l2b6 - --launches
  PROBE_ENV="$T $F" QOS_US=20 ./q4probe.sh w8-fspinqos-r$r iais:builder-l2b6 - --launches
done
./q4probe.sh --restore
