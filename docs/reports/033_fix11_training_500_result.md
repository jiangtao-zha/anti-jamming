# Task 033-fix11 CPPO 与 Standard PPO 的 500 轮对照

## 实验条件

沿用 033-fix10 的 672 条归档开发样本、21 个固定动作和 `ΔSINR + 2 × 检测成功` 奖励。CPPO 和 Standard PPO 各从种子 42、43、44 初始化，每个种子用 PyTorch 2.12.0 在 CPU 上训练 500 轮。每轮采样一次完整开发集，执行 3 个 epoch，每个 epoch 7 个 minibatch。优化器状态显示六次训练各执行了 10,500 次 Adam 更新。

三个进程并行运行独立试验，每个进程的 PyTorch 线程数沿用 4。数据和冻结配置与 24 轮基线的 Git 文件逐字节一致，前 24 轮的全部 144 条记录逐项一致。

## 末段训练奖励

图中细线是每轮采样奖励在三个种子上的均值。粗线是 25 轮向后滑动均值，阴影是平滑后各个种子的最小值到最大值。下表直接依据未经平滑的逐轮数据。

| 策略 | 第 401–450 轮平均奖励 | 第 451–500 轮平均奖励 | 末段差值 |
|---|---:|---:|---:|
| CPPO | 5.3497 | 5.3608 | +0.0111 |
| Standard PPO | 4.4011 | 4.4471 | +0.0460 |

CPPO 的第 401 至 500 轮均值变化较小，末段仍有单轮波动。Standard PPO 的末段均值上涨主要来自种子 42（+0.1303），另外两个种子分别变化 +0.0031 和 +0.0047。因此 CPPO 的总体奖励在末段趋稳，Standard PPO 有一次种子相关的末段抬升。该判断适用于这批固定开发样本的采样奖励。

## 留出样本

训练完成后在同一批 1,344 条留出样本上，用固定权重选择最高概率动作。表中为三个初始化的平均表现。

| 策略 | 24 轮奖励 | 500 轮奖励 | 奖励变化 | 500 轮 ΔSINR | 500 轮检测率 | 500 轮平均假峰数 |
|---|---:|---:|---:|---:|---:|---:|
| CPPO | 4.6244 | 4.8598 | +0.2354 | +3.6013 dB | 62.92% | 0.4722 |
| Standard PPO | 4.3048 | 4.4334 | +0.1286 | +3.2156 dB | 60.89% | 0.5394 |

CPPO 的 500 轮留出奖励高出 Standard PPO 0.4264 分，三个配对初始化均为正差。两种策略的平均假峰数较各自的 24 轮结果分别增加约 0.019 和 0.009。实时仿真中的在线权重更新仍未评估。

## 代码、核验与归档

| 文件 | 修改 |
|---|---|
| `scripts/evaluate_pairing_policies.py` | 给训练入口增加轮次参数，原调用默认使用 24 轮 |
| `scripts/trace_phase1_policy_training.py` | 支持配置轮次和独立试验进程数，逐轮记录奖励，核验 Adam 更新次数，绘制训练长曲线 |
| `docs/tasks/033_fix11_training_500.md` | 记录对照条件和验收标准 |

四项单测通过。两轮并行短测的 12 条记录与 24 轮基线开头逐项一致，六次训练均为 42 次更新。无效的 0 轮输入被拒绝。正式运行产生 3,000 条逐轮记录，六组记录都有第 1 至 500 轮，留出汇总与各初始化的成绩一致，训练 stderr 为空。

```bash
.venv/bin/python -B -m unittest discover -s tests -v
MPLBACKEND=Agg .venv/bin/python -B -m scripts.trace_phase1_policy_training --workers 3 --rounds 2 --output-dir "$(mktemp -d /tmp/033-fix11-smoke.XXXXXX)"
MPLBACKEND=Agg .venv/bin/python -B -m scripts.trace_phase1_policy_training --workers 3 --rounds 500 --output-dir "$(mktemp -d /tmp/033-fix11-replay.XXXXXX)"
```

输出在 `results/phase1/task033_fix11_training_500/`，包括逐轮数据、留出评分、奖励曲线和训练日志。审查分支为 `task/033-fix11-training-500`，基线提交为 `ef99c14404de5713cafb7d97b19136b66acb8500`，结果提交见 `version_history.txt`。工作区 Git 元数据只读，保存的分支可用 `training-500-history.bundle` 在 033-fix10 基线上恢复，代码与文档差异见 `review.diff`，全量改动统计见 `review.diffstat.txt`。
