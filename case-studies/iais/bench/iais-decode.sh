#!/bin/bash
# Run iais's own b70-decode from the image iais-serve serves, with iais-serve's model mount.
# usage: iais-decode.sh <ZE_AFFINITY_MASK> <tag> <b70-decode args...>
# Output: bench/runs/<UTC>_<tag>.log (stdout+stderr). GPUs: mask 0 = GPU0 (1d:00.0), 1 = GPU1 (21:00.0).
# TRACE="<unitrace opts>" runs b70-decode under unitrace (tools/pti-gpu build mounted at /opt/unitrace);
# trace files land in bench/runs/<UTC>_<tag>.trace/. Traced runs are for decomposition only, never for totals.
set -euo pipefail
MASK=$1; TAG=$2; shift 2
IMG=${IMG:-iais:1.9.1-sched2}
EX=<model-dir>
HERE=$(cd "$(dirname "$0")" && pwd)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$HERE/runs/${STAMP}_${TAG}.log
UT=$HERE/../tools/pti-gpu/tools/unitrace/build
EXTRA=(); ENTRY=/opt/b70/build/src/cli/b70-decode; PRE=()
if [ -n "${TRACE:-}" ]; then
  TD=$HERE/runs/${STAMP}_${TAG}.trace; mkdir -p "$TD"
  EXTRA=(-v "$UT":/opt/unitrace:ro -v "$TD":/trace -w /trace)
  ENTRY=/opt/unitrace/unitrace; read -r -a TOPTS <<< "$TRACE"
  PRE=("${TOPTS[@]}" /opt/b70/build/src/cli/b70-decode)
fi
{ echo "# mask=$MASK img=$IMG trace=${TRACE:-} args=$*"; echo "# start $(date -u +%FT%TZ)"; } > "$OUT"
docker run --rm --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" -e ZE_AFFINITY_MASK="$MASK" \
  --memory 80g --ulimit memlock=-1 \
  -v $EX:/q/qwen4-35b-a3b:ro -v <hf-cache>:/root/.cache/huggingface:ro "${EXTRA[@]}" \
  --entrypoint "$ENTRY" "$IMG" "${PRE[@]}" /q/qwen4-35b-a3b "$@" >> "$OUT" 2>&1
echo "# end $(date -u +%FT%TZ)" >> "$OUT"
echo "$OUT"
