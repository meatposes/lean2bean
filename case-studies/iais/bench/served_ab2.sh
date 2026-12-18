#!/bin/bash
# served_ab.sh TAG "ARMS": stop iais-serve, then for each arm "name|image|env1,env2,..." start a test server (container
# iais-ab, port 18094, prod's flags but no disk tier and no network alias), warm it, run ccload c1 and c4, remove it;
# iais-serve is started again at the end (always) and checked (q4probe.sh --restore).
# Logs and JSON in bench/runs/served-TAG/.
set -u
D=$(cd "$(dirname "$0")" && pwd)
TAG=$1; ARMS=$2; SECS=${SECS:-90}
OUT=$D/runs/served-$TAG; mkdir -p "$OUT"
EX=<model-dir>
SNAP=$D/runs/iais-serve-inspect.snapshot
cleanup() { docker rm -f iais-ab >/dev/null 2>&1; "$D/q4probe.sh" --restore; }
trap cleanup EXIT
if docker ps --format '{{.Names}}' | grep -qx iais-serve; then
  docker inspect iais-serve --format '{{.Config.Image}} {{json .Config.Cmd}} {{json .Config.Env}}' | sha256sum > "$SNAP"
  docker stop -t 80 iais-serve >/dev/null
fi
for arm in $ARMS; do
  name=${arm%%|*}; rest=${arm#*|}; img=${rest%%|*}; envs=${rest#*|}
  E=(); IFS=, read -ra kv <<< "$envs"; for x in "${kv[@]}"; do [ -n "$x" ] && E+=(-e "$x"); done
  docker rm -f iais-ab >/dev/null 2>&1
  until [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 90 ]; do sleep 5; done
  docker run -d --name iais-ab --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" -e ZE_AFFINITY_MASK=0,1 \
    --memory 80g --ulimit memlock=-1 -p 18094:8000 \
    -v $EX:/q/qwen4-35b-a3b:ro -v <hf-cache>:/root/.cache/huggingface:ro \
    -e B70_Q4_POOL_LEN=1835008 -e B70_PASS_SRPT=1 -e B70_QUEUE_DEPTH=64 -e B70_PASS_DECODE_PASSES=2 \
    -e B70_DECODE_STEPS_PER_PREFILL=4 "${E[@]}" "$img" /q/qwen4-35b-a3b --prefix-cache-gb 32 --parallel tp \
    --max-num-seqs 8 --kv-cache int8 --prefill-backend l0-int8 --n-gram-location ram --prefix-split-last >/dev/null
  t=0; until curl -sf -m3 localhost:18094/health >/dev/null; do sleep 5; t=$((t+5)); [ $t -ge 600 ] && break; done
  for w in 1 2 3; do
    curl -s -m180 localhost:18094/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model":"m","messages":[{"role":"user","content":"Count from 1 to 20."}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}' >/dev/null
  done
  echo "== $name img=$img env=$envs up after ${t}s" | tee -a "$OUT/summary.txt"
  python3 "$D/greedy_hash.py" http://localhost:18094/v1 2>&1 | tail -1 | tee -a "$OUT/summary.txt"
  for c in 1 4; do
    python3 "$D/${LOADER:-ccload.py}" http://localhost:18094/v1 $c "$SECS" "$OUT/$name-c$c.json" 2>&1 | tail -1 | tee -a "$OUT/summary.txt"
  done
  docker logs iais-ab > "$OUT/$name.server.log" 2>&1
  docker rm -f iais-ab >/dev/null
done
