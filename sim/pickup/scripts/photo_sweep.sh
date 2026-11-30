#!/usr/bin/env bash
# The repaint study's sweep on one GPU (photo_repaint.py, then photo_check.py on each set):
#   the region lock (the arm, gripper and objects held to the render until the noise falls to 0.95, 0.9 or 0.8; the
#   table's outline until 0.97) with both generators, and, from noise, what the generator is given (render, blur, depth, depth and segmentation, render
#   and depth), on every 18th or 27th frame of the `frames` set (12 or 8 frames, both cameras; at 30 to 60 s an image on a
#   shared GPU of a loaded machine). SDEdit strengths
#   0.7 to 0.92 were tried first and left the render almost unchanged (lab notebook).
#
#   PHOTO_INPUTS=<inputs> PHOTO_OUT=<dir> CUDA_VISIBLE_DEVICES=<GPU UUID> sim/pickup/scripts/photo_sweep.sh [names...]
# Names: the settings below (default: all). PICKUP_SAM2 names SAM 2.1's local copy.
set -euo pipefail
cd "$(dirname "$0")/../../.."
: "${PHOTO_INPUTS:?}" "${PHOTO_OUT:?}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
PY=${PHOTO_PY:-.venv/bin/python}

# Each setting: photo_repaint.py's arguments, then how many frames (every Nth of the 216).
declare -A SETTINGS=(
  [klein_lock90]="--model klein --control rgb --steps 16 --lock 0.9"
  [klein_lock90_t97]="--model klein --control rgb --steps 16 --lock 0.9 --lock_table 0.97"
  [klein_lock90_t985]="--model klein --control rgb --steps 16 --lock 0.9 --lock_table 0.985"
  [klein_lock80]="--model klein --control rgb --steps 16 --lock 0.8"
  [qwen_lock90]="--model qwen --control rgb --size 512 --steps 20 --lock 0.9 --offload"
  [qwen_lock90_t97]="--model qwen --control rgb --size 512 --steps 20 --lock 0.9 --lock_table 0.97 --offload"
  [klein_rgb]="--model klein --control rgb"
  [klein_blur]="--model klein --control blur"
  [klein_depth]="--model klein --control depth"
  [klein_depth_seg]="--model klein --control depth_seg"
  [klein_rgb_depth]="--model klein --control rgb_depth"
)
declare -A EVERY=(
  [klein_lock90]=18 [klein_lock90_t97]=18 [klein_lock90_t985]=18 [klein_lock80]=18
  [qwen_lock90]=27 [qwen_lock90_t97]=27
  [klein_rgb]=36 [klein_blur]=36 [klein_depth]=36 [klein_depth_seg]=36 [klein_rgb_depth]=36
)
ORDER=(klein_lock90 klein_lock90_t97 qwen_lock90 klein_lock90_t985 klein_lock80 klein_rgb klein_depth klein_depth_seg
  klein_blur klein_rgb_depth)
NAMES=("$@")
[ ${#NAMES[@]} -eq 0 ] && NAMES=("${ORDER[@]}")
mkdir -p "$PHOTO_OUT"
for name in "${NAMES[@]}"; do
  out="$PHOTO_OUT/$name"
  echo "[sweep] $(date -u '+%F %T') $name: ${SETTINGS[$name]}"
  nice -n 10 $PY -m sim.pickup.photo_repaint --inputs "$PHOTO_INPUTS" --out "$out" ${SETTINGS[$name]} \
    --every "${PHOTO_EVERY:-${EVERY[$name]}}" ${PHOTO_REPAINT_ARGS:-} 2>&1 | grep -v "it/s\]" | tail -3
  # checked already, and nothing repainted since: skip (a resumed sweep)
  if [ -f "$out/check.json" ] && [ -z "$(find "$out/frames" -name '*_224.png' -newer "$out/check.json" | head -1)" ]; then
    continue
  fi
  nice -n 10 $PY -m sim.pickup.photo_check --inputs "$PHOTO_INPUTS" --repaints "$out" > "$out/check.log" 2>&1 || \
    echo "[sweep] check failed: $out/check.log"
done
echo "[sweep] $(date -u '+%F %T') done"
