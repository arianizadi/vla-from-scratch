#!/usr/bin/env bash
# Phase B of the photoreal study: training on generated rooms against the procedural looks, at equal frame counts.
#
#   sim/pickup/scripts/photo_phase_b.sh data|prep|train|card [arm] [seed]
#
#   data   the clean and DART pick sets drawn again in the training rooms (photo_room_data.py; 3 copies per episode,
#          each in a room, as the pick-camera sets hold 3 copies: plain and two looks), under $PHOTO_DATA, linked into
#          data/lerobot; and the held-out val100 sets once each (a room per episode), for the validation loss
#   prep   their 1 s shards (preprocess_1s)
#   train  one arm and seed: procedural (the pick-camera sets: plain, lighting, camera, bench, bench_random), rooms (the
#          rooms sets only), mix (the procedural sets with the rooms sets as 25% of the samples); every arm: DINOv3
#          frozen (dp_dinov3_lang_frames_1s), DART 0.6 of the samples, 5M samples, the normalisation's scale floored at
#          0.05, the procedural sets' statistics; when the held-out shards exist, the trainer's validation loss after
#          every checkpoint (PICKUP_VAL_DATASETS) on the held-out sets of the arm's own kind (procedural: the val100
#          pick-camera sets, rooms: their room copies, mix: both), so that the checkpoint is picked fairly
#   card   the final averaged weights of an arm and seed: plain, the report card's held-out looks, held-out rooms
#          (the room scenario; PICKUP_ROOMS, PICKUP_ROOMS_TEST), 50 episodes each
#
# Environment: PHOTO_REPLAY (the checkout the pick sets replay with), PHOTO3D_PY (python with torch, gsplat, mujoco),
# PHOTO_ROOMS (rooms with splat_sim.pt), PHOTO_TRAIN_ROOMS ("room00 room01 room02 room03"), PHOTO_DATA,
# CUDA_VISIBLE_DEVICES; the rest as train_resilient.sh and eval.sh read them.
set -euo pipefail
cd "$(dirname "$0")/../../.."
stage=${1:?stage}; arm=${2:-}; seed=${3:-42}
CLEAN=ar4_pick_target_2k_rs_tail10
DART=ar4_pick_target_2k_rs_tail10_dart02
PC=(${CLEAN}_pc_1s ${DART}_pc_1s)
ROOMS=(photo_${CLEAN}_rooms photo_${DART}_rooms)
VCLEAN=ar4_pick_target_val100_rs_tail10
VDART=ar4_pick_target_val100_rs_tail10_dart02
PC_VAL=(${VCLEAN}_pc_1s ${VDART}_pc_1s)
ROOMS_VAL=(photo_${VCLEAN}_rooms photo_${VDART}_rooms)
CONFIG=dp_dinov3_lang_frames_1s
run() {  # the procedural arm's seed 42 is the port's own run of the same recipe
  if [ "$arm" = procedural ] && [ "$seed" = 42 ]; then echo "${CONFIG}_ar4_pick_target_pc_dart_5m_seed42"
  else echo "${CONFIG}_photo_${arm}_5m_seed${seed}"; fi
}

case $stage in
data)
  for src in $CLEAN $DART $VCLEAN $VDART; do
    out="$PHOTO_DATA/photo_${src}_rooms"
    [ -f "$out/meta/info.json" ] && continue
    case $src in *val100*) copies=1 ;; *) copies=3 ;; esac
    (cd "$PHOTO_REPLAY" && nice -n 10 "$PHOTO3D_PY" -m sim.pickup.photo_room_data --src "data/lerobot/$src" --out "$out" \
      --rooms "$PHOTO_ROOMS" --room_names ${PHOTO_TRAIN_ROOMS:-room00 room01 room02 room03} --copies $copies \
      --workers "$(( ${PHOTO_WORKERS:-8} > 16 ? 16 : ${PHOTO_WORKERS:-8} ))")  # at most 16
    ln -sfn "$out" "data/lerobot/photo_${src}_rooms"
  done ;;
prep)
  cd "${PHOTO_EVAL_TREE:-.}"  # preprocessed with the code that trains on them
  export PYTHONPATH="$PWD"  # the shared environment would import vla_foundry from another checkout
  for d in "${ROOMS[@]}" "${ROOMS_VAL[@]}"; do
    [ -f "data/preprocessed/${d}_1s/shards/stats.json" ] && continue
    PICKUP_WORKERS=$(( ${PICKUP_WORKERS:-16} > 16 ? 16 : ${PICKUP_WORKERS:-16} )) sim/pickup/scripts/preprocess.sh "$d" "${d}_1s" preprocess_1s
  done ;;
train)
  cd "${PHOTO_EVAL_TREE:-.}"  # trained with the code the procedural arm's own runs were (before the near-clip change)
  export PYTHONPATH="$PWD"  # the shared environment would import vla_foundry from another checkout
  case $arm in
    procedural) data="${PC[0]}+${PC[1]}"; weights=0.4,0.6 ;;
    rooms) data="${ROOMS[0]}_1s+${ROOMS[1]}_1s"; weights=0.4,0.6 ;;
    mix) data="${PC[0]}+${PC[1]}+${ROOMS[0]}_1s+${ROOMS[1]}_1s"; weights=0.3,0.45,0.1,0.15 ;;
    *) echo "arm: procedural, rooms or mix" >&2; exit 1 ;;
  esac
  case $arm in
    procedural) val=("${PC_VAL[@]}") ;;
    rooms) val=("${ROOMS_VAL[0]}_1s" "${ROOMS_VAL[1]}_1s") ;;
    mix) val=("${PC_VAL[@]}" "${ROOMS_VAL[0]}_1s" "${ROOMS_VAL[1]}_1s") ;;
  esac
  for d in "${val[@]}"; do [ -f "data/preprocessed/$d/shards/manifest.jsonl" ] || val=(); done  # all or none
  if [ ${#val[@]} -gt 0 ]; then export PICKUP_VAL_DATASETS=$(IFS=+; echo "${val[*]}"); fi
  PICKUP_DATA_WEIGHTS=$weights PICKUP_STATS_DATASETS="${PC[*]}" PICKUP_NUM_CHECKPOINTS=10 \
  PICKUP_ABOUT="photoreal study, phase B, arm $arm: $data (weights $weights), DINOv3, DART 0.6, 5M, seed $seed" \
    sim/pickup/scripts/train_resilient.sh $CONFIG "$data" "$(run)" 5000000 \
    --hparams.seed "$seed" --data.seed "$seed" --data.normalization.epsilon 0.05 \
    --data.num_workers "${PHOTO_LOADERS:-4}" ;;  # 4 data loaders: the machine's CPUs are oversubscribed
card)
  # evaluated with the code the pick-camera sets were drawn with (PHOTO_EVAL_TREE: 8607a76 with the room scenario
  # beside it), as their own runs are: the wrist camera's near clip changed after it
  cd "${PHOTO_EVAL_TREE:-.}"
  export PYTHONPATH="$PWD"  # the shared environment would import vla_foundry from another checkout
  exp=experiments/pickup/$(run)
  ckpt=$(ls "$exp"/checkpoints/checkpoint_*.pt | sort -V | tail -1)
  for sc in ${PHOTO_CARD_SCENARIOS:-plain lighting/test camera/test bench/test room/test}; do
    out=results/pickup/$(run)/pick_target_${sc//\//_}
    [ -f "$out/results.json" ] && continue
    args=(--random_start --leaf_fix)
    [ "$sc" != plain ] && args+=(--scenario "$sc")
    case $sc in room*) export PICKUP_SIM_PYTHON="$PHOTO3D_PY" ;; *) unset PICKUP_SIM_PYTHON ;; esac
    PICKUP_CHECKPOINT=$ckpt PICKUP_WEIGHTS=ema PICKUP_OUT=$out \
      sim/pickup/scripts/eval.sh "$exp" pick_target "${PHOTO_EPISODES:-50}" "${args[@]}"
  done ;;
*) echo "stage: data, prep, train or card" >&2; exit 1 ;;
esac
