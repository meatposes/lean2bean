#!/bin/bash
# T006 window A (P-027): latency constants on GPU0; iais-serve stopped, restored after.
cd <repo>/case-studies/iais/bench
docker inspect iais-serve --format '{{.Config.Image}} {{json .Config.Cmd}} {{json .Config.Env}}' | sha256sum > runs/iais-serve-inspect.snapshot
docker stop -t 80 iais-serve > /dev/null
trap "./q4probe.sh --restore > runs/t006a-restore.log 2>&1; cat runs/t006a-restore.log" EXIT
L=runs/t006a-$(date -u +%Y%m%dT%H%M%SZ).log
ZE_AFFINITY_MASK=0 timeout 400 ./t005_lat t005_lat_bmg.bin 9 > $L 2>&1; echo "exit $?" >> $L
echo "-> $L"; cat $L
