#!/usr/bin/env bash
# Colab / 云端 Linux GPU 一键初始化脚本（零本地大文件占用）
set -euo pipefail

PROJECT_DIR="${1:-/content/agent-post-training}"
cd "$PROJECT_DIR"

echo "[1/3] 检查并安装 uv..."
if ! command -v uv >/dev/null 2>&1; then
  pip install -q uv
fi

echo "[2/3] 安装项目核心 + 评测 + 向量检索依赖..."
uv pip install --system -e ".[dev,eval,dense]"

echo "[3/3] 运行全量单元测试核验环境健康..."
pytest -v
echo "=== Colab 环境初始化完成 ==="
