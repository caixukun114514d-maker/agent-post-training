# Phase 3–4 Multi-Turn RLVR 算法配置与 RAGEN-2 坍塌监控指南

## 1. 五大论文算法映射（本地 `train_local_rl.py` & 云端 `verl` 一一对应）

| 算法 | 论文出处 | 核心改动 | 本地实训开关 (`train_local_rl.py`) | 云端 `verl` 对应脚本 |
| :--- | :--- | :--- | :--- | :--- |
| **Vanilla GRPO** | DeepSeekMath / DeepSeek-R1 (*Nature 2025*) | 组内 `(r - mean) / std` 归一化 + `seq_mean` 对称裁剪 (`0.2 / 0.2`) | `--algo grpo` | `bash configs/rl/run_cloud_verl_rl.sh grpo` |
| **Dr.GRPO** | *Understanding R1-Zero-Like Training* (`2503.20783`) | 去掉 `/ std` 难度偏置与 `1/|o|` 长度偏置（固定常数分母） | `--algo dr_grpo` | `bash configs/rl/run_cloud_verl_rl.sh dr_grpo` |
| **DAPO** | *DAPO* (*NeurIPS 2025*, `2503.14476`) | **Clip-Higher** (`0.2/0.28`) + **Dynamic Sampling** 丢弃零方差组 + **Token-Level PG Loss** + **Overlong Reward Shaping** | `--algo dapo` | `bash configs/rl/run_cloud_verl_rl.sh dapo` |
| **GSPO** | *Group Sequence Policy Optimization* (Qwen, `2507.18071`) | log 空间序列级几何平均重要性比率 + 序列级微幅裁剪 (`3e-4 / 4e-4`) | `--algo gspo` | `bash configs/rl/run_cloud_verl_rl.sh gspo` |
| **GiGPO** | *Group-in-Group Policy Optimization* (*NeurIPS 2025*, `2505.10978`) | Episode 级组内优势 + 基于确定性沙箱状态哈希锚点的 Step 级微观优势 | `--algo gigpo` | 在 `verl_adapter.py` 启用 `step_anchors` 接入 |

## 2. 上云防烧钱铁律（80G 显卡必做）

1. 先本地跑通 39 项单元测试（含 `test_observation_mask_guarantees_zero_gradient_in_token_and_gspo_losses` 与 64 并发隔离压测）；
2. 上云后必先 `DRY_RUN=1 bash configs/rl/run_cloud_verl_rl.sh dapo` 跑 3 步，确认显存留 15%+ 余量且 `<tool_response>` 零梯度；
3. 夜间长跑开启 `AUTO_SHUTDOWN=1` 防空转计费。

## 3. RAGEN-2 坍塌监控指标说明（`collapse_monitor.py`）

- `zero_std_group_ratio` ≥ 60%：警告零梯度浪费，需开启 Dynamic Sampling 或筛除送分题；
- `template_similarity` ≥ 0.72：触发 `COLLAPSE_ALERT`，代表不同任务开始输出高度雷同的思考模板；
- `action_state_mi_proxy` ≤ 0.10：代表首轮工具选择几乎与任务状态无关；
- `format_mean >= 0.10` 且 `outcome_mean <= 0.15`：触发 Format Reward Hacking 警报，应确保 `format_bonus_mode: require_positive_outcome`。
