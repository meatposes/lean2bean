#!/bin/bash
cd <repo>/case-studies/iais/bench
export Q4PROBE_KEEP_DOWN=1
./q4probe.sh w3-c1-mb0 iais:builder-l2b2 - --launches
PROBE_ENV=B70_TP_MAIL_BF16=1 ./q4probe.sh w3-c1-mb1 iais:builder-l2b2 - --launches
./q4probe.sh w3-rows-mb0 iais:builder-l2b2 - rows
PROBE_ENV=B70_TP_MAIL_BF16=1 ./q4probe.sh w3-rows-mb1 iais:builder-l2b2 - rows
./q4probe.sh --restore
