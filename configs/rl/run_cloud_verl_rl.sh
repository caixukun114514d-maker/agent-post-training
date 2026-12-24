#!/usr/bin/env bash
# 云端 1×80G 生产级 verl 多轮 RL 启动与防空烧自动关机脚本
# 用法：
#   1) 必先 3-step Dry-run:  DRY_RUN=1 bash configs/rl/run_cloud_verl_rl.sh dapo
#   2) 正式跑并自动关机:     AUTO_SHUTDOWN=1 bash configs/rl/run_cloud_verl_rl.sh dapo

set -euo pipefail

ALGO="${1:-dapo}"
DRY_RUN="${DRY_RUN:-0}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
CORPUS_PATH="${CORPUS_PATH:-data/research/corpus.jsonl}"
DENSE_INDEX="${DENSE_INDEX:-data/research/dense_index}"

echo "=== [1/3] 启动本地多 Worker 异步检索微服务 (BM25 + FAISS RRF) ==="
RESEARCH_CORPUS_PATH="${CORPUS_PATH}" RESEARCH_DENSE_INDEX_DIR="${DENSE_INDEX}" \
  python scripts/run_search_server.py --workers 4 --host 127.0.0.1 --port 8765 \
  > outputs/search_server.log 2>&1 &
SEARCH_PID=$!
trap 'kill ${SEARCH_PID} 2>/dev/null || true' EXIT
sleep 3
curl -sf http://127.0.0.1:8765/health && echo " -> 检索服务健康"

EXTRA_ARGS=""
if [[ "${DRY_RUN}" == "1" ]]; then
  EXTRA_ARGS="trainer.total_training_steps=3 trainer.experiment_name=dryrun_${ALGO}"
  echo "=== [Dry-Run 模式] 仅执行 3 步验证显存/吞吐/loss_mask ==="
fi

case "${ALGO}" in
  grpo)
    ALGO_ARGS="actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean"
    ;;
  dr_grpo)
    ALGO_ARGS="algorithm.norm_adv_by_std_in_grpo=false actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm"
    ;;
  dapo)
    ALGO_ARGS="actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.28 actor_rollout_ref.actor.loss_agg_mode=token-mean"
    ;;
  gspo)
    ALGO_ARGS="actor_rollout_ref.actor.clip_ratio_low=0.0003 actor_rollout_ref.actor.clip_ratio_high=0.0004"
    ;;
  *)
    echo "[ERROR] 不支持的算法预设: ${ALGO}" && exit 1
    ;;
esac

echo "=== [2/3] 启动 verl Multi-Turn RL (${ALGO}) ==="
python -m verl.trainer.main_ppo \
  --config-path "$(pwd)/configs/rl" \
  --config-name verl_multiturn_dapo \
  trainer.experiment_name="qwen3_4b_${ALGO}" \
  ${ALGO_ARGS} \
  ${EXTRA_ARGS}

echo "=== [3/3] 训练正常结束 ==="
if [[ "${AUTO_SHUTDOWN}" == "1" ]]; then
  echo "已启用防空烧保护：10 分钟后自动关机（可随时 Ctrl+C 取消）..."
  sleep 600 && shutdown -h now
fi
