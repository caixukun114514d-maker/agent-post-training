#!/usr/bin/env bash
# Phase 2 备选框架（ms-swift）主线 SFT 一键启动脚本：Qwen/Qwen3-4B-Instruct-2507
# 前置：已通过 scripts/verify_sft_mask.py（normalize-tool-role=user）6 项硬断言

set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}"
DATASET_PATH="${DATASET_PATH:-data/processed/tool_sandbox_sft/sft_curated.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/checkpoints/qwen3_4b_sft_msswift}"

swift sft \
  --model "${MODEL_ID}" \
  --train_type lora \
  --dataset "${DATASET_PATH}" \
  --torch_dtype bfloat16 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 \
  --lora_rank 32 \
  --lora_alpha 64 \
  --target_modules all-linear \
  --max_length 4096 \
  --gradient_checkpointing true \
  --warmup_ratio 0.05 \
  --eval_steps 50 \
  --save_strategy epoch \
  --logging_steps 5 \
  --output_dir "${OUTPUT_DIR}"
