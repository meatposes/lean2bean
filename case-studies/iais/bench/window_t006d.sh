#!/bin/bash
# T006 window D: P-031 crossing then combine-like reader, GPU0+1; iais-serve restored after.
cd <repo>/case-studies/iais/bench
docker inspect iais-serve --format '{{.Config.Image}} {{json .Config.Cmd}} {{json .Config.Env}}' | sha256sum > runs/iais-serve-inspect.snapshot
docker stop -t 80 iais-serve > /dev/null
trap "./q4probe.sh --restore > runs/t006d-restore.log 2>&1; cat runs/t006d-restore.log" EXIT
L=runs/t006d-$(date -u +%Y%m%dT%H%M%SZ).log
ZE_AFFINITY_MASK=0,1 timeout 300 ./t006x t006_bmg.bin 21 > $L 2>&1; echo "t006x exit $?" >> $L
echo "-> $L"; cat $L
