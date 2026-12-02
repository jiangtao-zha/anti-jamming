# Task 038 多步 PPO 状态转移与 200 步试验

## 基线与现有调用链

500 轮结果已经提交为 `eeab32203f7e5bab0993af3f19c03e9ef26603ab`。本地 `task/033-fix11-training-500` 与 `origin/task/033-fix11-training-500` 的本地跟踪引用指向该提交。原曲线和留出结果在 `results/phase1/task033_fix11_training_500/evaluation/`。

`scripts/evaluate_pairing_policies.py` 的归档回放为每条样本设置 `done=True`，样本独立计算，采样顺序每轮打乱。`rl_framework/train.py` 较旧的在线入口能够收集连续多步，但 `AntiJamEnv.step` 的处理结果用于当步评分，下一步观测由环境使用同一已选类别重新生成。当前实现没有显式的动作到下一状态依赖。旧入口的两种策略还使用不同的动作参数方式，因此该入口中的比较同时改变了观测和动作参数。

`PPOAgent.update` 通过 `done` 阻断跨回合的优势传播，最后一条记录的下一状态值取零。该实现适合缓冲区结束于回合终点的情况。若缓冲区在回合中途截断，则需要区分截断与终止，并使用下一状态值引导优势计算。

## 独立合成队列实验

队列动作选择常规或快速服务。新请求按种子固定，动作减少的积压进入下一状态，并影响后续等待成本。在同一初始积压和同一到达序列下，两个首步动作把下一步积压分别变成 2 和 0。随后执行相同动作，奖励分别为 −0.20 和 0.00。试验范围是合成服务队列。

两种策略共享 PPO-Clip 更新、动作、回合、种子和观测信息。CPPO 以 CNN 编码 `2 × 8` 的积压和请求历史，再接入剩余时间。Standard PPO 将相同信息展平输入 MLP。每个种子用 200 个训练交互步，也就是 10 个完整的 20 步回合。每回合执行四次 Adam 更新。两种 PPO 使用种子 42、43、44。固定规则根据当前积压和剩余时间选择服务档位。

每 20 个训练步在同样的 48 条留出到达序列上以固定权重评测，包含第 0 步。曲线横轴是训练交互步数，纵轴是 20 步累计奖励的评测均值，阴影覆盖三个初始化的最小值到最大值。训练只采集训练场景，评测交互单独计数。

| 策略 | 第 0 步平均回报 | 第 200 步平均回报 |
|---|---:|---:|
| CPPO（CNN） | −23.255 | −23.255 |
| Standard PPO（MLP） | −17.397 | −17.397 |
| 固定规则 | −8.608 | −8.608 |

CPPO 在种子 42 和 43 上与 Standard PPO 同分，在种子 44 上较低。两种 PPO 的第 200 步结果均与各自初始化的评测分数相同。每个终点评分都与某一恒定服务档位的分数相同。这次 200 步实验验证了多步转移和训练链路，未观察到评测回报提升或 CPPO 优势。

## 改动、核验与归档

| 文件 | 用途 |
|---|---|
| `scripts/benchmark_multistep_queue.py` | 独立的队列、转移检验、训练、评测和画图，重用 `PPOAgent` 和 `RolloutBuffer` |
| `docs/tasks/038_multistep_queue_benchmark.md` | 试验范围和验收标准 |

已有四项单测通过。正式试验核对了 1,200 条训练记录、60 个回合终点、66 个评测检查点和六次各 40 步的 Adam 更新。训练 stderr 为空。旧仿真环境和原训练入口保持在 500 轮基线上。

```bash
.venv/bin/python -B -m unittest discover -s tests -v
MPLBACKEND=Agg .venv/bin/python -B -m scripts.benchmark_multistep_queue --output-dir "$(mktemp -d /tmp/038-queue-benchmark.XXXXXX)"
```

输出在 `results/multistep_queue/task038/`。审查分支为 `task/038-multistep-queue-benchmark`，基点为 `eeab322`。结果提交见 `version_history.txt`，可用 `multistep-queue-history.bundle` 在 500 轮基线上导入，相关差异见 `review.diff` 与 `review.diffstat.txt`。
