# Task 038 多步 PPO 训练检验

## 目标与依据

核对 500 轮基线提交，并审视其训练采样、环境转移和终止标记。用独立的合成服务队列进行 200 个环境交互步的多步对照。必读 `AGENTS.md`、`ROADMAP.md`、`docs/tasks/033_fix11_training_500.md`、`rl_framework/environment.py`、`rl_framework/ppo_agent.py` 和 `scripts/evaluate_pairing_policies.py`。

## 范围与验收

- 保留归档训练和既有仿真入口。独立队列仅重用通用 PPO-Clip 和轨迹缓冲区。
- 两个服务档位改变队列的下一状态。验证相同初始队列和相同到达序列下，不同动作导致不同的下一步积压和后续奖励。
- 两种 PPO 输入相同的历史和剩余时间，使用同一训练步预算和种子。每回合 20 步，每个种子从头训练 10 回合。固定规则作为额外基线。
- 提供逐步奖励、每 20 步的独立评测、200 步末的对照和图像。评测场景使用共同种子。记录训练和评测步数的区别。

## 测试

```bash
.venv/bin/python -B -m unittest discover -s tests -v
MPLBACKEND=Agg .venv/bin/python -B -m scripts.benchmark_multistep_queue --output-dir "$(mktemp -d /tmp/038-queue-benchmark.XXXXXX)"
```
