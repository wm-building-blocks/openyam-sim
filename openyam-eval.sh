#!/usr/bin/env bash
# openyam-eval: OpenYAM Sim V2.3b closed-loop eval inside the container.
#   openyam-eval --smoke                                   FK/IK check + renders the 5 tasks' seed-0 start scenes
#   openyam-eval --policy-port P --tag NAME [options] [-- extra eval_openyam_v2.py args]
#       --seeds 0,1,...,7      (default all 8 -> 5 tasks x 8 = 40 episodes, as the leaderboard)
#       --tasks all|a,b        (default all)
#       --ar-window-chunks N   (default 0; the leaderboard's AR models used their own value)
#       --render-port N        (default 19300; give each container on one host its own)
#   openyam-eval bash | python ...                         a shell / the eval's Python
# The policy server must answer http://127.0.0.1:P/act from inside the container (run with --network host).
# Results: /data/ziqiao/openyam_mujoco/ckpt_eval/NAME/results.jsonl (+ seed-0 MP4s) -> mount a host folder there.
# Defaults are the V2.3b leaderboard settings (see docs/docker.md for the few switches).
set -euo pipefail
ROOT=/data/ziqiao/openyam_mujoco
PY=$ROOT/.venv/bin/python
BLENDER=/data/ziqiao/tools/blender/blender
cd "$ROOT"

case "${1:-}" in
  bash|sh) exec "$@" ;;
  python|python3) shift; exec "$PY" "$@" ;;
esac

RPORT=${RENDER_PORT:-19300}; PPORT=""; TAG=""; SEEDS=0,1,2,3,4,5,6,7; TASKS=all; ARWIN=0; SMOKE=0; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --policy-port) PPORT=$2; shift 2 ;;
    --tag) TAG=$2; shift 2 ;;
    --seeds) SEEDS=$2; shift 2 ;;
    --tasks) TASKS=$2; shift 2 ;;
    --ar-window-chunks) ARWIN=$2; shift 2 ;;
    --render-port) RPORT=$2; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
if [ "$SMOKE" = 0 ] && { [ -z "$PPORT" ] || [ -z "$TAG" ]; }; then
  echo "need --policy-port and --tag (or --smoke); see --help" >&2; exit 2
fi

mkdir -p ckpt_eval/logs
CLOG=ckpt_eval/logs/cycles_${RPORT}.log
"$BLENDER" --background --python cycles_render_service_v2.py -- --port "$RPORT" --device optix --samples 4 > "$CLOG" 2>&1 &
CPID=$!
trap 'kill $CPID 2>/dev/null || true; wait $CPID 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  "$PY" -c "import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('127.0.0.1', $RPORT)); s.close()" 2>/dev/null && break
  if ! kill -0 "$CPID" 2>/dev/null; then echo "Cycles renderer failed to start:" >&2; cat "$CLOG" >&2; exit 1; fi
  sleep 1
done

COMMON=(--render-port "$RPORT" --init-pose anvil_home --placement-suite wide --use-real-calib)
if [ "$SMOKE" = 1 ]; then
  "$PY" -u -c "import eval_openyam_v2 as e; e.verify_fk_ik_contract(); print('FK/IK contract OK')"
  "$PY" -u eval_openyam_v2.py --ckpt-tag smoke --out-subdir smoke --tasks all --seeds 0 --render-only "${COMMON[@]}"
  ls -l ckpt_eval/smoke/
  echo "SMOKE OK"
  exit 0
fi

"$PY" -u eval_openyam_v2.py \
  --ckpt-tag "$TAG" --out-subdir "$TAG" --policy-port "$PPORT" \
  --tasks "$TASKS" --seeds "$SEEDS" --max-chunks 32 --exec-steps 32 --ar-window-chunks "$ARWIN" \
  --gripper-threshold 0.5 --infer-pause-s 0.6 --save-videos "${COMMON[@]}" "${EXTRA[@]}"
