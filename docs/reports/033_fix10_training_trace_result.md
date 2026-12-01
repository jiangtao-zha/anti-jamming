# Task 033-fix10 CPPO 与 Standard PPO 训练记录

## 训练与评测

033-fix9 使用 PyTorch 在归档的开发样本上短训练 CPPO。在线阶段实时生成和处理仿真样本，固定权重作出决策并评分。本次沿用该开发集，补录 CPPO 的逐轮采样奖励，并按相同口径短训练 Standard PPO。运行使用 PyTorch 2.12.0 和 CPU。

每次初始化以 672 条开发样本训练 24 轮。每轮按当前策略从同一组 21 个离散动作中为每条样本采样一次，从预计算矩阵读取该动作的即时奖励 `ΔSINR + 2 × 检测成功`。每次决策单独结束。两种模型都调用 `PPOAgent.update` 进行 PPO-Clip 更新，使用 Adam。每轮 3 个 epoch，每个 epoch 7 个 minibatch，每批 96 条。在六次运行中，从 Adam 状态核实每次初始化实际执行了 504 步更新。

| 策略 | 模型输入 | 特征提取 |
|---|---|---|
| CPPO | 归一化的回波幅度和相位 `2 × 1024`，以及 7 类干扰的 one-hot | 一维 CNN 编码幅相后拼接类别 |
| Standard PPO | 同样的干扰类别 one-hot | MLP 编码类别 |

曲线按三次初始化（42、43、44）取平均。每个点是该轮更新前实际采样到的平均奖励，阴影是三个种子的最小值到最大值。CPPO 从第 1 轮的 1.988 到第 24 轮的 4.479，Standard PPO 从 1.884 到 3.975。

## 留出结果

训练结束后，两种模型在同一批 1,344 条留出样本上取最高概率动作。下表是三个初始化的均值。

| 策略 | 平均奖励 | 平均 ΔSINR | 检测率 | 平均假峰数 |
|---|---:|---:|---:|---:|
| CPPO | 4.624 | +3.368 dB | 62.82% | 0.453 |
| Standard PPO | 4.305 | +3.115 dB | 59.47% | 0.530 |

CPPO 在三个初始化上的留出奖励均高于同种子的 Standard PPO，平均差为 0.320 分，检测率高 3.35 个百分点。实验比较了信号与类别输入的 CNN 策略和类别输入的 MLP 策略，两者的输入和特征提取器共同变化。结果的适用范围为冻结仿真设置与这批留出样本。Standard PPO 的实时仿真对照与实时交互更新权重尚未运行。

## 修改与核验

| 文件 | 作用 |
|---|---|
| `scripts/evaluate_pairing_policies.py` | 增加可选逐轮记录回调。回调读取当前批次的实际动作，训练和评分继续使用原入口 |
| `scripts/trace_phase1_policy_training.py` | 使用冻结归档训练两种模型，核对 Adam 步数，计算留出分数并绘图 |
| `docs/tasks/033_fix10_training_trace.md` | 固定实验口径、范围和验收条件 |

四项单测通过。核对了 144 条逐轮记录和六次初始化的优化器步数，CPPO 的三个种子各五项留出指标与 033-fix9 同种子在线回放一致。训练日志无 stderr 输出。

```bash
MPLBACKEND=Agg .venv/bin/python -B -m unittest discover -s tests -v
MPLBACKEND=Agg .venv/bin/python -B -m scripts.trace_phase1_policy_training --output-dir "$(mktemp -d /tmp/033-fix10-replay.XXXXXX)"
```

实验文件在 `results/phase1/task033_fix10_training_trace/`。`evaluation/` 下含逐轮 CSV、各初始化及汇总留出指标和 PNG。旁边的 `training.stdout.txt` 记录更新次数和最终指标。

审查分支为 `task/033-fix10-training-trace`，从 `f9a736c4f3d9fcdd4f99af3cf842fed34dba5aae` 建立，实现提交为 `0b27efb0e9d04a2283dd8360680468864de28ad8`。结果提交见 `version_history.txt`。工作区 Git 元数据只读，独立审查分支可通过 `training-trace-history.bundle` 在 033-fix9 基点上恢复。Git 差异和统计见 `review.diff` 与 `review.diffstat.txt`。
