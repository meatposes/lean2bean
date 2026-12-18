#!/bin/bash
cd <repo>/case-studies/iais/bench
export Q4PROBE_KEEP_DOWN=1
./q4probe.sh w4-c1-sp0 iais:builder-l2b3 - --launches
PROBE_ENV=B70_TP_MAIL_SGPOLL=1 ./q4probe.sh w4-c1-sp1 iais:builder-l2b3 - --launches
./q4probe.sh w4-rows-sp0 iais:builder-l2b3 - rows
PROBE_ENV=B70_TP_MAIL_SGPOLL=1 ./q4probe.sh w4-rows-sp1 iais:builder-l2b3 - rows
./q4probe.sh --restore
