#!/bin/bash
# T005 window D (P-022): t005_l0 on GPU0 (side-by-side lists); iais-serve stopped, restored after.
cd <repo>/case-studies/iais/bench
docker inspect iais-serve --format '{{.Config.Image}} {{json .Config.Cmd}} {{json .Config.Env}}' | sha256sum > runs/iais-serve-inspect.snapshot
docker stop -t 80 iais-serve > /dev/null
trap "./q4probe.sh --restore > runs/t005d-restore.log 2>&1; cat runs/t005d-restore.log" EXIT
L=runs/t005d-$(date -u +%Y%m%dT%H%M%SZ).log
ZE_AFFINITY_MASK=0 timeout 400 ./t005_l0 t005_l0_bmg.bin 1000 15 > $L 2>&1; echo "exit $?" >> $L
echo "-> $L"; sed -n '/P-022/,$p' $L
