# Task 039 独立的马尔可夫状态转移

## 目标与依据

保留单步基点 `eeab322`，在独立分支验证六类状态、四个强度档位和 21 个模式编号的概率模型。必读 `AGENTS.md`、`ROADMAP.md`、`docs/tasks/033_fix11_training_500.md`、`rl_framework/ppo_agent.py`。本任务的类别和档位按本轮确定的独立矩阵演化，接收模式记录上一步动作。200 步训练使用独立合成任务。

## 设置与验收

- 类别保持概率 0.80，各其他类别概率 0.04。档位允许自循环和相邻移动，默认边界保持 0.90，内部保持 0.80。支持配置矩阵、末类变体概率和回合长度。
- 末类有两个抽象变体，初始或进入时抽样，留在该类时保持。类别和档位初始均匀，模式初始为 0，回合默认 16 步。
- 检查概率非负性和归一化、默认状态可达性、实际单链及联合采样频率、种子复现、动作独立性和回合终止。现有单步代码和记录保留在基线。
- 合成回报独立于概率模块，模式切换成本为 0。CPPO 和 Standard PPO 使用同一观测信息和预算，按 12 个完整回合训练 192 步。记录逐步轨迹和留出评测，输出曲线。验收关注实现与概率模型的一致性。

## 验证与运行

```bash
.venv/bin/python -B -m unittest discover -s tests -v
MPLBACKEND=Agg .venv/bin/python -B -m scripts.benchmark_markov_modes --output-dir "$(mktemp -d /tmp/039-markov.XXXXXX)"
```
