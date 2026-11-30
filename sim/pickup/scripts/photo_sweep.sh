#!/usr/bin/env bash
# The repaint study's sweep on one GPU (photo_repaint.py, then photo_check.py on each set):
#   what the generator is given (render, blur, depth, depth and segmentation, render and depth), how far from the render
#   it starts (SDEdit strength), and the two generators, on every 9th frame of the `frames` set (24 frames, both
#   cameras), then the clips (flicker) for the settings named in PHOTO_CLIPS.
#
#   PHOTO_INPUTS=<inputs> PHOTO_OUT=<dir> CUDA_VISIBLE_DEVICES=<GPU UUID> sim/pickup/scripts/photo_sweep.sh [names...]
# Names: the settings below (default: all). PICKUP_SAM2 names SAM 2.1's local copy.
set -euo pipefail
cd "$(dirname "$0")/../../.."
: "${PHOTO_INPUTS:?}" "${PHOTO_OUT:?}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
PY=${PHOTO_PY:-.venv/bin/python}
EVERY=${PHOTO_EVERY:-9}

declare -A SETTINGS=(
  [klein_rgb]="--model klein --control rgb"
  [klein_blur]="--model klein --control blur"
  [klein_depth]="--model klein --control depth"
  [klein_depth_seg]="--model klein --control depth_seg"
  [klein_rgb_depth]="--model klein --control rgb_depth"
  [klein_rgb_s80]="--model klein --control rgb --strength 0.8 --steps 8"
  [klein_rgb_s60]="--model klein --control rgb --strength 0.6 --steps 8"
  [qwen_rgb]="--model qwen --control rgb"
  [qwen_rgb_depth]="--model qwen --control rgb_depth"
  [qwen_depth]="--model qwen --control depth"
  [qwen_rgb_s80]="--model qwen --control rgb --strength 0.8"
)
ORDER=(klein_rgb klein_blur klein_depth klein_depth_seg klein_rgb_depth klein_rgb_s80 klein_rgb_s60 qwen_rgb qwen_rgb_depth qwen_depth qwen_rgb_s80)
NAMES=("$@")
[ ${#NAMES[@]} -eq 0 ] && NAMES=("${ORDER[@]}")
mkdir -p "$PHOTO_OUT"
for name in "${NAMES[@]}"; do
  out="$PHOTO_OUT/$name"
  echo "[sweep] $(date -u '+%F %T') $name: ${SETTINGS[$name]}"
  nice -n 10 $PY -m sim.pickup.photo_repaint --inputs "$PHOTO_INPUTS" --out "$out" ${SETTINGS[$name]} \
    --every "$EVERY" ${PHOTO_REPAINT_ARGS:-} 2>&1 | grep -v "it/s\]" | tail -3
  nice -n 10 $PY -m sim.pickup.photo_check --inputs "$PHOTO_INPUTS" --repaints "$out" > "$out/check.log" 2>&1 || \
    echo "[sweep] check failed: $out/check.log"
done
echo "[sweep] $(date -u '+%F %T') done"
