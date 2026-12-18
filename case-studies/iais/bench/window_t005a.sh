#!/bin/bash
# T005 window A (G4, assumption A-020): qwen4exp_tp_wire_test --stress-data on GPU0+GPU1, iais-serve stopped, restored after.
cd <repo>/case-studies/iais/bench
SECS=${SECS:-900}
docker stop -t 30 iais-serve > /dev/null
trap "./q4probe.sh --restore > runs/t005a-restore.log 2>&1" EXIT
R=$(getent group render | cut -d: -f3)
L=runs/t005a-stress-data-$(date -u +%Y%m%dT%H%M%SZ).log
docker run --rm --device /dev/dri --group-add $R -e ZE_AFFINITY_MASK=0,1 \
  --entrypoint /opt/b70/build/tests/qwen4exp_tp_wire_test iais:builder-l2b11em --stress-data $SECS > $L 2>&1
echo "exit $? -> $L"; tail -n 25 $L
