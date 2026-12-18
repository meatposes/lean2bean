#!/bin/bash
# q4probe.sh TAG IMG [probe args...]: stop iais-serve, run tools/probe/qwen4_dflash_rounds (tp, int8 KV) from builder
# image IMG on GPU0+GPU1, log to bench/runs/q4probe-TAG.log, then start iais-serve again (always) and check it.
# Default probe args: one request, 32 rounds, the 8-row verify list profiled (--launches).
# Several runs in one window: Q4PROBE_KEEP_DOWN=1 skips the restart (the caller restarts with `q4probe.sh --restore`).
set -u
D=$(cd "$(dirname "$0")" && pwd)
RUNS=$D/runs
EX=<model-dir>
HF=<hf-cache>
DR=$(basename "$(ls -d $HF/hub/models--urakozz--Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound/snapshots/* | head -1)")
PROMPTS=<iais-src>/tests/golden/prompts
SNAP=$RUNS/iais-serve-inspect.snapshot

restore() {
  docker rm -f q4probe >/dev/null 2>&1
  docker start iais-serve >/dev/null
  local t=0
  until curl -sf -m3 localhost:18084/health >/dev/null; do sleep 5; t=$((t+5)); [ $t -ge 600 ] && break; done
  local ok try
  for try in 1 2 3; do
  ok=$(curl -s -m120 localhost:18084/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"x","messages":[{"role":"user","content":"Say OK."}],"max_tokens":64,"reasoning_effort":"none"}' \
    | python3 -c 'import sys,json; r=json.load(sys.stdin); m=r["choices"][0]["message"]; print(len(m.get("content") or "")+len(m.get("reasoning_content") or ""))' 2>/dev/null)
  [ -n "$ok" ] && break
  done
  local now=$(docker inspect iais-serve --format '{{.Config.Image}} {{json .Config.Cmd}} {{json .Config.Env}}' | sha256sum | cut -c1-16)
  local was=$(cut -c1-16 "$SNAP")
  echo "iais-serve back after ${t}s; chat reply chars=${ok:-FAIL} (try $try); config $([ "$now" = "$was" ] && echo same || echo CHANGED)"
}
if [ "${1:-}" = "--restore" ]; then restore; exit; fi

TAG=$1; IMG=$2; shift 2
ARGS=("$@"); [ ${#ARGS[@]} -eq 0 ] && ARGS=(- --launches)
OUT=$RUNS/q4probe-$TAG.log
PENV=(); for e in ${PROBE_ENV:-}; do PENV+=(-e "$e"); done
# CPUSET: --cpuset-cpus for the probe container; QOS_US: hold /dev/cpu_dma_latency at that many us while the probe
# runs (PM QoS, process-scoped: released when it exits), through a shell entrypoint that keeps the fd open
PROBE=/opt/b70/build/tools/probe/qwen4_dflash_rounds
HOSTX=(); [ -n "${CPUSET:-}" ] && HOSTX+=(--cpuset-cpus "$CPUSET")
if [ -n "${QOS_US:-}" ]; then
  HOSTX+=(--device /dev/cpu_dma_latency -e QOS_US="$QOS_US" --entrypoint /bin/sh)
  HOSTX+=("$IMG" -c 'exec 3>/dev/cpu_dma_latency; echo "$QOS_US" >&3; exec "$0" "$@"' "$PROBE")
  IMGARG=()
else
  HOSTX+=(--entrypoint "$PROBE")
  IMGARG=("$IMG")
fi
if docker ps --format '{{.Names}}' | grep -qx iais-serve; then
  docker inspect iais-serve --format '{{.Config.Image}} {{json .Config.Cmd}} {{json .Config.Env}}' | sha256sum > "$SNAP"
  docker stop -t 80 iais-serve >/dev/null
fi
[ "${Q4PROBE_KEEP_DOWN:-0}" = 1 ] || trap restore EXIT
until [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 90 ]; do sleep 5; done
{ echo "# q4probe $TAG img=$IMG $(docker image inspect $IMG --format '{{.Id}}' | cut -c8-19) args=${ARGS[*]} cpuset=${CPUSET:-} qos=${QOS_US:-} env=${PROBE_ENV:-} $(date -u +%FT%TZ)"; } > "$OUT"
docker run --rm --name q4probe --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" -e ZE_AFFINITY_MASK=0,1 -e B70_PROBE_PLE=ram "${PENV[@]}" ${B70_PROBE_GAPS:+-e B70_PROBE_GAPS=1} \
  --memory 80g --ulimit memlock=-1 -v $EX:/q:ro -v $HF:/hf:ro -v $PROMPTS:/p:ro \
  "${HOSTX[@]}" "${IMGARG[@]}" /q /hf/hub/models--urakozz--Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound/snapshots/$DR /p/${PROMPT:-q4exp_4k.ids} tp ${ROUNDS:-32} \
  "${ARGS[@]}" --kv-cache int8 >> "$OUT" 2>&1
echo "probe exit $? -> $OUT"
