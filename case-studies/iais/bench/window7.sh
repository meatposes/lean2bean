#!/bin/bash
cd <repo>/case-studies/iais/bench
export Q4PROBE_KEEP_DOWN=1
export PROBE_ENV="B70_TP_SUBMIT_TRACE=1"
N0="0-15,32-47"
for r in 1 2; do
  ./q4probe.sh w7-base-r$r iais:builder-l2b5 - --launches
  QOS_US=20 ./q4probe.sh w7-qos-r$r iais:builder-l2b5 - --launches
  CPUSET=$N0 ./q4probe.sh w7-numa-r$r iais:builder-l2b5 - --launches
  CPUSET=$N0 QOS_US=20 ./q4probe.sh w7-both-r$r iais:builder-l2b5 - --launches
done
./q4probe.sh --restore
