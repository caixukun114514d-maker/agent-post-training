# Agent Post-Training: Unified Multi-Turn Tool-Use & Deep Research

基于 **Qwen2.5-3B → Qwen2.5-7B** 的统一多轮 Agent 后训练实战项目，融合 **多轮工具调用（状态沙箱 + BFCL v3 Multi-Turn）** 与 **Deep Research（多跳检索 + 安全计算推理）**，按分阶段渐进方式落地完整闭环：

1. **Phase 0（当前）**：统一多轮协议、Observation Loss Masking 验证、本地高速离线检索服务、SQLite 确定性状态沙箱、分层 Verifiable Reward 与端到端 Runner。
2. **Phase 1**：自动化评测基线（Eval Harness）与 5 维诊断指标报表（ID + OOD + BFCL v3 Multi-Turn）。
3. **Phase 2**：轨迹蒸馏 + 拒绝采样（RFT）+ 自纠错轨迹构造 + 带 Observation 掩码的 SFT 冷启动。
4. **Phase 3**：基于 `verl` 的多轮在线强化学习（Multi-Turn GRPO）与 Reward Hacking 治理。
5. **Phase 4**：阶段消融、跨任务迁移消融与作品集报告交付。

> 详细执行手册、原理拆解、省钱算力 SOP、踩坑速查与面试准备清单见：[执行与全流程指南](docs/execution-roadmap.md)。  
> 实践前置知识体系（5 篇黄金因果主线，含完整公式与 PyTorch 源码推演）见：[知识笔记总索引](docs/notes/README.md)。

## 环境初始化（Python 3.12 + uv）

```powershell
cd e:\ai\antigravity\学习\agent-post-training
uv sync --python 3.12 --extra dev
```

## 快速验证

```powershell
# 运行全部单元测试
uv run pytest -v

# 运行端到端 Mock Agent 冒烟演示（环境 A 多跳检索+计算 + 环境 B 报错自修正+DB 终态验证）
uv run python scripts/smoke_demo.py

# 启动本地异步检索微服务（默认 127.0.0.1:8765）
uv run python scripts/run_search_server.py
```

## 目录结构

```text
configs/                 协议与环境 YAML 配置
data/sample/             自包含多跳示例语料（零下载即可运行单测与冒烟）
src/agent_posttrain/
  protocol/              统一标签协议、容错/严格解析器、Qwen2.5 系统提示词渲染
  envs/research/         环境 A：本地 BM25/混合检索、FastAPI 检索服务、AST 安全计算器、ResearchEnv
  envs/tool_sandbox/     环境 B：内存 SQLite 电商售后沙箱、8 个严格校验工具、种子任务与终态 Verifier
  rewards/               分层可验证奖励函数（Outcome + Format + Efficiency/Repeat Penalty）
  harness/               多轮 AgentRunner 与 SFT/RL Observation Loss Masking 转换器
scripts/                 检索服务启动脚本与端到端冒烟脚本
tests/                   核心模块单元测试与并发压测
```
