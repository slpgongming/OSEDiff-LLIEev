#!/usr/bin/env bash
set -euo pipefail
# 八卡 cjl：从相同 Stage3/decoder 初值比较两种 encoder。默认四卡总 batch 8。
ROOT="${PROJECT_ROOT:-/home/data1/cjl/OSEDiff_Project}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/cjl/.conda/envs/osediff/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
KIND="${RUN_KIND:-idea9}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/TrainedWeights/idea9_indoor_20261118_$KIND}"
STAGE1="${STAGE1_CHECKPOINT:-$ROOT/TrainedWeights/osediff_lle_5-14-1935/checkpoints/model_94001.pkl}"
STAGE3="${EVENT_LORA_CHECKPOINT:-$ROOT/TrainedWeights/OSEDiff_stage3_10-1-1700/checkpoints/model_final.pkl}"
INIT="${REFINEMENT_INIT_CHECKPOINT:-$ROOT/TrainedWeights/OSEDiff_stage4_10-28-2230/launch/paired_refinement_initialization.pt}"
ENC="${RGB_EVENT_PRETRAINED_ROOT:-$ROOT/TrainedWeights/REencoder/SDE_indoor}"
SD="${PRETRAINED_MODEL:-/home/data1/cjl/PretrainedModel/stable-diffusion-2-1-base}"
DATA="${TRAIN_DATA_ROOT:-/home/data/Chen_data/SDE_dataset/sde_in_release/train}"
case "$KIND" in idea9) bins=5 ;; hdrev) bins=1 ;; *) exit 2 ;; esac
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
args=( -m torch.distributed.run --standalone --nproc_per_node="${#devices[@]}" "$REPO/train_idea3_decoder_refinement.py"
  --pretrained_model_name_or_path "$SD" --stage1_checkpoint "$STAGE1" --event_lora_checkpoint "$STAGE3"
  --train_data_root "$DATA" --output_dir "$OUTPUT_DIR" --rgb_event_pretrained_root "$ENC"
  --refinement_encoder "$KIND" --decoder_refinement_variant legacy_fused --refinement_fusion_mode both
  --event_lora_variant residual_cross_attn --event_lora_targets auto --unet_lora_active_parts "${UNET_LORA_ACTIVE_PARTS:-LightContributor}" --unet_lora_trainable_parts none
  --mod_channels 64 --modulation_scale 0.1 --event_channels 5 --event_bins 5 --clora_event_active_bins 5 --rgb_event_active_bins "$bins"
  --decoder_fusion_weight 1.0 --generator_timestep 500 --image_size 256 --frozen_backbone_fp32 --global_step_lr_schedule --h1_guidance_steps 0
  --lambda_l2 1 --lambda_lpips 0.1 --lambda_edge 0.1 --learning_rate 1e-4 --seed 42 --mixed_precision fp16
  --train_batch_size "${TRAIN_BATCH_SIZE:-2}" --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}"
  --max_train_steps "${MAX_TRAIN_STEPS:-40000}" --num_train_epochs 100 --checkpointing_steps "${CHECKPOINTING_STEPS:-2000}"
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-2}" --log_steps 20 --report_to tensorboard --run_name "$KIND-indoor" )
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  args+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
else
  args+=(--decoder_refinement_init_checkpoint "$INIT" --pair_decoder_across_encoders)
fi
if [[ "${1:-}" == --print-command ]]; then printf '%q ' "$PYTHON_BIN" "${args[@]}"; printf '\n'; exit 0; fi
for f in "$STAGE1" "$STAGE3" "$ENC/Encoder_I.pth" "$ENC/Encoder_E.pth"; do test -f "$f" || { echo "Missing $f" >&2; exit 1; }; done
if [[ "$KIND" == hdrev ]]; then test -f "$ENC/Merge.pth"; fi
test -d "$SD" && test -d "$DATA"
if [[ -z "${RESUME_FROM_CHECKPOINT:-}" && -e "$OUTPUT_DIR/run_config.json" ]]; then echo "Existing run: set RESUME_FROM_CHECKPOINT." >&2; exit 1; fi
cd "$REPO"
exec "$PYTHON_BIN" -u "${args[@]}"
