#!/usr/bin/env bash
set -euo pipefail

# ELoRA v2 Stage 2A Pilot 启动脚本（保持全部 Stage 1 普通 UNet LoRA 激活且冻结）。
# 用法：
#   主推荐（proj_in,proj_out）：TARGETS=proj_in,proj_out bash train_scripts/train_elora_v2_pilot.sh
#   默认对比（q,v,out）：       TARGETS=q,v,out bash train_scripts/train_elora_v2_pilot.sh

SD_MODEL="${SD_MODEL:-/PATH/stable-diffusion-2-1-base}"
TRAIN_ROOT="${TRAIN_ROOT:-/PATH/SDE_indoor/train}"
STAGE1_CKPT="${STAGE1_CKPT:-/PATH/stage1/model_best.pkl}"
SCENE_SPLIT="${SCENE_SPLIT:-scene_split.json}"
TARGETS="${TARGETS:-proj_in,proj_out}"
STRIDES="${STRIDES:-8,16}"
TIMESTEP="${TIMESTEP:-500}"
MAX_STEPS="${MAX_STEPS:-5000}"
VAL_EVERY="${VAL_EVERY:-500}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
NUM_GPUS="${NUM_GPUS:-2}"
REPORT_TO="${REPORT_TO:-swanlab}"
RUN_TAG="${TARGETS//,/_}"
OUTPUT_DIR="${OUTPUT_DIR:-experience/elora_v2_pilot_${RUN_TAG}}"

accelerate launch \
  --multi_gpu \
  --num_processes "${NUM_GPUS}" \
  --mixed_precision bf16 \
  train_event_film_lora_osediff.py \
  --stage 2 \
  --event_lora_variant elora_v2 \
  --event_lora_targets "${TARGETS}" \
  --elora_strides "${STRIDES}" \
  --elora_rank 16 \
  --elora_alpha 4.0 \
  --elora_activity_tau 0.5 \
  --elora_activity_deadzone 0.5 \
  --elora_block_scope decoder \
  --mod_channels 32 \
  --mod_num_heads 4 \
  --mod_window_size 8 \
  --event_representation polarity10 \
  --vae_encode_mode mode \
  --unet_lora_active_parts down,mid,up \
  --unet_lora_trainable_parts none \
  --pretrained_model_name_or_path "${SD_MODEL}" \
  --train_data_root "${TRAIN_ROOT}" \
  --scene_split "${SCENE_SPLIT}" \
  --scene_subset train \
  --stage1_checkpoint "${STAGE1_CKPT}" \
  --output_dir "${OUTPUT_DIR}" \
  --image_size 256 \
  --generator_train_timestep "${TIMESTEP}" \
  --regularizer_train_timestep "${TIMESTEP}" \
  --train_batch_size "${BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --max_train_steps "${MAX_STEPS}" \
  --checkpointing_steps 500 \
  --val_every "${VAL_EVERY}" \
  --val_scene_subset validation \
  --val_max_samples 24 \
  --learning_rate_event 1e-4 \
  --learning_rate_event_up 3e-4 \
  --elora_weight_decay 1e-4 \
  --lr_scheduler constant_with_warmup \
  --lr_warmup_steps 200 \
  --lambda_l2 1.0 \
  --lambda_lpips 1.0 \
  --lambda_ev_focus 0.5 \
  --lambda_shuffled_gate 0.5 \
  --lambda_luma 2.5 \
  --lambda_quiet 1.0 \
  --shuffled_event_prob 0.15 \
  --rgb_deg_prob_start 0.7 \
  --rgb_deg_prob_end 0.3 \
  --lambda_smooth 0.0 \
  --lambda_mod 0.0 \
  --lambda_vsd 0.0 \
  --lambda_vsd_lora 0.0 \
  --mixed_precision bf16 \
  --report_to "${REPORT_TO}" \
  --swanlab_run_name "elora_v2_pilot_${RUN_TAG}"
