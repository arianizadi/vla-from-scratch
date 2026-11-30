#!/usr/bin/env bash
# Cosmos3-Nano-Sim-Transfer on photo_cosmos.py's requests, with NVIDIA's cosmos-framework (its own environment):
# the distilled 4-step schedule, full history, eager, guardrails off, layers streamed from CPU memory (a shared GPU).
#
#   COSMOS_DIR=<cosmos-framework checkout> SIM_TRANSFER=<checkpoint dir> SIM_TOKENIZER=<text_tokenizer dir> \
#   SIM_VAE=<Wan2.2_VAE.pth> PHOTO_COSMOS=<photo_cosmos.py --out> CUDA_VISIBLE_DEVICES=<GPU UUID> \
#   sim/pickup/scripts/photo_cosmos.sh [request name pattern]
set -euo pipefail
: "${COSMOS_DIR:?}" "${SIM_TRANSFER:?}" "${SIM_TOKENIZER:?}" "${SIM_VAE:?}" "${PHOTO_COSMOS:?}"
PATTERN=${1:-*}
cd "$COSMOS_DIR"
unset PYTHONPATH COSMOS_DISTILLATION_IMPL
export COSMOS_INTERNAL=0 COSMOS_TRAINING=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
DEFAULTS=.agents/skills/cosmos3-inference-simulation-transfer/assets/sample_args.json
for req in "$PHOTO_COSMOS"/requests/$PATTERN.json; do
  name=$(basename "$req" .json)
  control=${name##*_}
  out="$PHOTO_COSMOS/generated/$control/$name"
  [ -d "$out" ] && ls "$out"/*.mp4 > /dev/null 2>&1 && continue
  echo "[cosmos] $(date -u '+%F %T') $name"
  start=$(date +%s)
  nice -n 10 .venv/bin/python -m cosmos_framework.scripts.inference -i "$req" -o "$out" \
    --checkpoint-path "$SIM_TRANSFER" --config-file "$SIM_TRANSFER/config.json" --credential-path "" \
    --experiment-overrides model.config.tokenizer.bucket_name= \
      model.config.tokenizer.object_store_credential_path_pretrained= \
      "model.config.tokenizer.vae_path=$SIM_VAE" \
      model.config.vlm_config.tokenizer.config_variant=hf \
      "model.config.vlm_config.tokenizer.pretrained_model_name=$SIM_TOKENIZER" \
      model.config.vlm_config.pretrained_weights.enabled=False \
      model.config.teacher_forcing_frames_per_chunk=1 model.config.kv_cache_dtype=null \
    --defaults-file "$DEFAULTS" --autoregressive=True \
    --cp-size 1 --cfgp-size 1 --dp-shard-size 1 --dp-replicate-size 1 \
    --num-outputs 1 --max-num-seqs 1 --num-steps 4 --guidance 1 --control-guidance 1 \
    --kv-cache-inference-size 0 --attention-sink-size 0 \
    --no-use-torch-compile --no-use-cuda-graphs --no-condition-stream-encode --no-diffusion-cache \
    --prompt-upsampling=False --no-guardrails ${COSMOS_ARGS:---enable-layerwise-offload} 2>&1 | tail -4
  echo "[cosmos] $name: $(( $(date +%s) - start )) s"
done
