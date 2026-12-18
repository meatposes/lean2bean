#!/bin/bash
cd <repo>/case-studies/iais/bench
export Q4PROBE_KEEP_DOWN=1
T="B70_TP_SUBMIT_TRACE=1"
PROBE_ENV="$T" ./q4probe.sh w6-c1-base iais:builder-l2b5 - --launches
PROBE_ENV="$T NEOReadDebugKeys=1 EnableDirectSubmission=1" ./q4probe.sh w6-c1-ds1 iais:builder-l2b5 - --launches
PROBE_ENV="$T NEOReadDebugKeys=1 EnableDirectSubmission=0" ./q4probe.sh w6-c1-ds0 iais:builder-l2b5 - --launches
PROBE_ENV="$T NEOReadDebugKeys=1 EnableDirectSubmission=1" ./q4probe.sh w6-c1-ds1-r2 iais:builder-l2b5 - --launches
./q4probe.sh --restore
