#!/usr/bin/env bash
# Generated rooms, end to end on one GPU: the empty bench repainted (Qwen-Image-Edit-2511, the bench's outline held),
# camera-path videos from it (Wan2.2-Fun-5B-Control-Camera), a splat fitted to them (MapAnything, gsplat), registered
# to the simulator, and composites of photo_inputs.py's frames.
#
#   PHOTO_ROOMS=<photo_rooms.py --out> PHOTO_INPUTS=<inputs with poses> PHOTO_OUT=<dir> PHOTO3D_PY=<3D env python>
#   VIDEOX_FUN=<VideoX-Fun checkout> WAN_FUN=<Wan2.2-Fun-5B-Control-Camera> MAPANYTHING=<map-anything weights>
#   CUDA_VISIBLE_DEVICES=<GPU UUID> sim/pickup/scripts/photo_rooms.sh room00 room01 ...
set -euo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
: "${PHOTO_ROOMS:?}" "${PHOTO_INPUTS:?}" "${PHOTO_OUT:?}" "${PHOTO3D_PY:?}" "${VIDEOX_FUN:?}" "${WAN_FUN:?}" "${MAPANYTHING:?}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} MKL_NUM_THREADS=${MKL_NUM_THREADS:-16}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SEEDS="$PHOTO_OUT/seeds"
for room in "$@"; do
  bank=A
  [ "${room#room}" -ge "${PHOTO_HELDOUT_FROM:-4}" ] && bank=B  # rooms from PHOTO_HELDOUT_FROM on: prompt bank B
  echo "[rooms] $(date -u '+%F %T') $room (bank $bank): seed"
  nice -n 10 .venv/bin/python -m sim.pickup.photo_repaint --inputs "$PHOTO_ROOMS" --set "$room" --cams front \
    --out "$SEEDS" --model qwen --control rgb --size 1024 --steps 20 --lock 0.9 --lock_table "${PHOTO_TABLE_LOCK:-0.97}" --lock_edge "${PHOTO_TABLE_EDGE:-3}" \
    --bank $bank --offload 2>&1 | grep "done:" || true
  echo "[rooms] $(date -u '+%F %T') $room: videos"
  (cd "$VIDEOX_FUN" && nice -n 10 "$PHOTO3D_PY" "$REPO/sim/pickup/photo_orbit.py" --rooms "$PHOTO_ROOMS" --seeds "$SEEDS" \
    --weights "$WAN_FUN" --only "$room" ${PHOTO_ORBIT_ARGS:-} 2>&1 | grep "\[orbit\]\|Error\|error" || true)
  echo "[rooms] $(date -u '+%F %T') $room: splat"
  nice -n 10 "$PHOTO3D_PY" sim/pickup/photo_splat.py recon --room "$PHOTO_ROOMS/$room" --seed "$SEEDS/$room/front_1024.png" \
    --mapanything "$MAPANYTHING" 2>&1 | grep "\[splat\]\|Error" || true
  nice -n 10 "$PHOTO3D_PY" sim/pickup/photo_splat.py register --room "$PHOTO_ROOMS/$room" \
    --seed "$SEEDS/$room/front_1024.png" 2>&1 | grep "\[splat\]\|Error" || true
  # the gallery's composites are CPU work (0.4 s a frame): in the background, the next room's seed and videos on the GPU
  (nice -n 10 "$PHOTO3D_PY" sim/pickup/photo_splat.py composite --room "$PHOTO_ROOMS/$room" --inputs "$PHOTO_INPUTS" \
    --out "$PHOTO_OUT/composite_$room" 2>&1 | grep "\[splat\]\|Error" || true) &
done
wait
echo "[rooms] $(date -u '+%F %T') done"
