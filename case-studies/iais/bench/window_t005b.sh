#!/bin/bash
# T005 window B (P-018, P-019, P-020): t005_l0 on GPU0, t005_p2p on GPU0+GPU1; iais-serve stopped, restored after.
cd <repo>/case-studies/iais/bench
docker inspect iais-serve --format '{{.Config.Image}} {{json .Config.Cmd}} {{json .Config.Env}}' | sha256sum > runs/iais-serve-inspect.snapshot
docker stop -t 80 iais-serve > /dev/null
trap "./q4probe.sh --restore > runs/t005b-restore.log 2>&1; cat runs/t005b-restore.log" EXIT
L=runs/t005b-$(date -u +%Y%m%dT%H%M%SZ).log
{ echo "# t005b $(date -u +%FT%TZ)"
  ZE_AFFINITY_MASK=0 timeout 300 ./t005_l0 t005_l0_bmg.bin 1000 15; echo "t005_l0 exit $?"
  source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1
  ZE_AFFINITY_MASK=0,1 timeout 300 ./t005_p2p 21; echo "t005_p2p exit $?"
} > $L 2>&1
echo "-> $L"; cat $L
