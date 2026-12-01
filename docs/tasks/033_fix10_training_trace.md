# Task 033-fix10 记录 CPPO 与 Standard PPO 训练过程

## 目标与依据

按 033-fix9 的开发集和动作设置记录 PyTorch 训练每轮的奖励，补齐 Standard PPO 对照。必读 `AGENTS.md`、`ROADMAP.md`、`docs/tasks/033_fix9_phase1_online.md`、`scripts/evaluate_pairing_policies.py` 与 `rl_framework/ppo_agent.py`。上轮 CPPO 在归档开发样本上更新权重，在线仿真部分固定权重评分。

## 范围与方法

- 沿用 672 条开发样本、七类场景、四档强度和 21 个固定动作。两个模型共用随机种子 42、43、44、PPO 更新和奖励。CPPO 由 CNN 提取幅相特征并接收类别，Standard PPO 由 MLP 处理类别。
- 每个初始化遍历开发集 24 次，每次采样后做 3 个 epoch，每个 minibatch 为 96 条。记录实际采样奖励和 Adam 步数。变更限于记录和对照入口。
- 在同一批 1,344 条留出样本上用固定权重贪心评分，检验 CPPO 与 033-fix9 同种子结果的数值一致性。图按三个初始化的记录给出均值及最小到最大范围。

## 验收与复跑

每种方法应有 72 个逐轮记录，每次独立初始化应有 504 次 Adam 更新。输出训练曲线、每种子及汇总留出成绩，并记录输入和训练方式。

```bash
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m scripts.trace_phase1_policy_training --output-dir "$(mktemp -d /tmp/033-fix10-replay.XXXXXX)"
```
