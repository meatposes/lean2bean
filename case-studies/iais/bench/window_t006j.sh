#!/bin/bash
# T006 window J (P-037): hc_down_i8 at 8 rows standalone (t006_ktime), iais l2b4's binaries, GPU0; cold (48 weight
# copies) and warm (1); iais-serve restored after.
cd <repo>/case-studies/iais/bench
docker inspect iais-serve --format '{{.Config.Image}} {{json .Config.Cmd}} {{json .Config.Env}}' | sha256sum > runs/iais-serve-inspect.snapshot
K=/tmp/t006k; rm -rf $K; mkdir -p $K
cid=$(docker create iais:1.9.1-l2b4); docker cp $cid:/opt/b70/build/kernels/. $K/ > /dev/null; docker rm $cid > /dev/null
docker stop -t 80 iais-serve > /dev/null
trap "./q4probe.sh --restore > runs/t006j-restore.log 2>&1; cat runs/t006j-restore.log; rm -rf $K" EXIT
L=runs/t006j-$(date -u +%Y%m%dT%H%M%SZ).log
A="b2367488 b131072 b8704"
for pass in 1 2; do for c in 48 1; do
  for v in "A_R4 2" "R4 2" "R2 4" "R1 8" "A_R4_SC 2"; do set -- $v
    ZE_AFFINITY_MASK=0 timeout 60 ./t006_ktime $K/q4_hc_down_i8_M8_N272_KS32_$1_D2048L256.bin q4_hc_down_i8 512 17 $2 96 $c 0 $A >> $L 2>&1
  done
  ZE_AFFINITY_MASK=0 timeout 60 ./t006_ktime $K/q4_hc_down_i8_M8_N272_KS32_D2048L256.bin q4_hc_down_i8 512 17 1 96 $c 0 $A >> $L 2>&1
done; done
ZE_AFFINITY_MASK=0 timeout 60 ./t006_ktime $K/noop.bin noop 16 1 1 96 1 0 b64 >> $L 2>&1
echo "-> $L"; cat $L
