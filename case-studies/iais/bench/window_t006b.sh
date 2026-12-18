#!/bin/bash
# T006 window B: iais's own kernel benches for the HC chain (combine at M 1-16, down rows), GPU0; iais-serve restored after.
cd <repo>/case-studies/iais/bench
docker inspect iais-serve --format '{{.Config.Image}} {{json .Config.Cmd}} {{json .Config.Env}}' | sha256sum > runs/iais-serve-inspect.snapshot
docker stop -t 80 iais-serve > /dev/null
trap "./q4probe.sh --restore > runs/t006b-restore.log 2>&1; cat runs/t006b-restore.log" EXIT
L=runs/t006b-$(date -u +%Y%m%dT%H%M%SZ).log
R=$(getent group render | cut -d: -f3)
for m in --bench-hc-norm-tree --bench-hc8 --bench-hc-rows; do
  docker run --rm --device /dev/dri --group-add $R -e ZE_AFFINITY_MASK=0 --entrypoint /opt/b70/build/tests/qwen4exp_kernels_test \
    iais:builder-l2b14 $m >> $L 2>&1; echo "$m exit $?" >> $L
done
echo "-> $L"; grep -E "bench|exit" $L | head -60
