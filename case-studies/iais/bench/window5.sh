#!/bin/bash
cd <repo>/case-studies/iais/bench
export Q4PROBE_KEEP_DOWN=1
for r in 1 2; do
  PROBE_ENV="B70_TP_SUBMIT_TRACE=1" ./q4probe.sh w5-c1-spin0-r$r iais:builder-l2b4 - --launches
  PROBE_ENV="B70_TP_SUBMIT_TRACE=1 B70_SIDE_SPIN_US=2000" ./q4probe.sh w5-c1-spin1-r$r iais:builder-l2b4 - --launches
done
./q4probe.sh --restore
