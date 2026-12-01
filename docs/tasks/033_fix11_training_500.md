# Task 033-fix11 CPPO 与 Standard PPO 训练 500 轮

## 目标与依据

从随机初始化分别训练两种 PPO 各 500 轮，检查采样奖励在后段是否趋稳，补充逐轮对照和最终留出评测。必读 `AGENTS.md`、`ROADMAP.md`、`docs/tasks/033_fix10_training_trace.md`、`docs/reports/033_fix10_training_trace_result.md` 和 `scripts/trace_phase1_policy_training.py`。033-fix10 已完成同协议下的 24 轮对照。

## 设置与验收

- 两种方法共用上轮的 672 条离线开发样本、21 个固定动作、奖励定义、优化器参数和三个初始化种子。每轮各用 3 个 epoch 和 7 个 minibatch。禁止调整动作、仿真配置、模型结构和 PPO 更新逻辑。
- 每次初始化从头训练 500 轮，记录实际采样奖励和 10,500 次 Adam 更新。两种方法合计 3,000 条逐轮记录。每次拟合完成后固定权重在相同的 1,344 条留出样本上评测。
- 比较前 24 轮与已归档曲线，检查轮次配置及并行执行是否保持既有口径。主图以轮次为横轴、平均采样奖励为纵轴，保留逐轮均值，用 25 轮向后滑动均值展示趋势。报告比较第 401–450 轮和第 451–500 轮，并记录最终留出表现。

## 测试与复跑

```bash
.venv/bin/python -B -m unittest discover -s tests -v
MPLBACKEND=Agg .venv/bin/python -B -m scripts.trace_phase1_policy_training --workers 3 --rounds 500 --output-dir "$(mktemp -d /tmp/033-fix11-replay.XXXXXX)"
```
