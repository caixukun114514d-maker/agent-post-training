#!/usr/bin/env bash
# 第 1 周云端 / Colab 一键构建双域正式数据底座脚本（全部产物落在云端高速盘，不占本机空间）
set -euo pipefail

PROJECT_DIR="${1:-/content/agent-post-training}"
DATA_ROOT="${2:-/content/agent-posttrain-data}"
cd "$PROJECT_DIR"

echo "=== [Step 1] 生成考场 B 千级 SQLite 题库 + 100% Oracle 校验 ==="
python scripts/generate_tool_sandbox_tasks.py \
  --train-size 840 \
  --dev-size 150 \
  --ood-size 99 \
  --seed 2026 \
  --output-dir "$DATA_ROOT/tool_sandbox"

echo "=== [Step 2] 拉取 HotpotQA / 2Wiki / MuSiQue 构建考场 A 语料库与 FAISS 索引 ==="
python scripts/build_research_corpus.py \
  --output-dir "$DATA_ROOT/research" \
  --hotpot-train 2000 \
  --hotpot-dev 200 \
  --wiki2-ood 150 \
  --musique-ood 150 \
  --max-docs 100000 \
  --build-dense-index \
  --dense-model "BAAI/bge-base-en-v1.5"

echo "=== 第 1 周双域数据底座构建完成：$DATA_ROOT ==="
ls -lh "$DATA_ROOT/tool_sandbox" "$DATA_ROOT/research"
