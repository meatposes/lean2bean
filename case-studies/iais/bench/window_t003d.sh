#!/bin/bash
# T003 window D (P-013): qwen4exp_tp_wire_test --wide against l2b8 binaries (bench/refk-l2b8), 5 runs an image,
# images interleaved: l2b8 (control), l2b10p2, l2b10p4. iais-serve stopped for the window and restored after.
cd <repo>/case-studies/iais/bench
docker stop -t 30 iais-serve > /dev/null
trap "./q4probe.sh --restore > runs/t003d-restore.log 2>&1" EXIT
R=$(getent group render | cut -d: -f3)
for i in 1 2 3 4 5; do
  for img in l2b8 l2b10p2 l2b10p4; do
    docker run --rm --device /dev/dri --group-add $R -e ZE_AFFINITY_MASK=0,1 -v $PWD/refk-l2b8:/ref:ro \
      --entrypoint /opt/b70/build/tests/qwen4exp_tp_wire_test iais:builder-$img --wide /ref q4m \
      > runs/t003d-$img-r$i.log 2>&1
    echo "$img r$i exit $? $(grep -h "time\|bitwise\|FAIL" runs/t003d-$img-r$i.log | tr "\n" " ")"
  done
done
