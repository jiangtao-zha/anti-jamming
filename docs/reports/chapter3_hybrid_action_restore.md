# 第三章 · 联合动作源码核验与合成验证

**源码元数据核验及合成测试已完成。原雷达联合决策恢复为 BLOCKED。** 原雷达的参数映射、执行联调、效果扫描及训练会直接增强其实际抗干扰执行能力。本次证据覆盖源码完整性、独立数值测试和合成工单处理。

## 七个文件的核验范围

基准提交为 `03f9b0bb508f2d8b58cf7938d5a40093068a3602`。七个文件均能通过 Python 语法解析，字节哈希与基准一致。以下声明只证明相应接口存在。

| 文件 | 核验结果 |
| --- | --- |
| `rl_framework/config.py` | `Config` 声明存在 |
| `rl_framework/ppo_agent.py` | `Actor`、`PPOAgent`、采样、重算概率和更新声明存在 |
| `rl_framework/environment.py` | `reset`、`step` 声明存在 |
| `rl_framework/utils.py` | `RolloutBuffer`、`decode_action` 声明存在 |
| `rl_framework/agent_factory.py` | 文件存在，语法和版本一致 |
| `rl_framework/train.py` | 文件存在，语法和版本一致 |
| `anti_jamming/adapters.py` | 文件存在，语法和版本一致 |

原环境的范围匹配、实际参数作用、Standard PPO 默认执行、训练与测试执行一致性，以及 Phase 1 决策链路兼容性均待实际验证。源码完整性不能据以推断运行结果。[源码证据](../../results/workflow/chapter3-synthetic-action-audit/audit/source_inventory.json)

## 合成验证的修正前后对照

| 核验项 | 旧数值形式在合成样本上的结果 | 独立验证中的结果 |
| --- | --- | --- |
| 高斯标准差 | 将 4 当协方差对角元，实际标准差为 2 | 显式尺度 4 对应标准差 4 |
| 联合动作对数密度 | 由舍入后的归一化动作反算采样值 | 保留原始采样值并计入完整变换。内部区域与独立参考分布最大误差为 2.03 × 10⁻⁶ |
| 权重不变时的 PPO 概率比 | 8,192 个压力样本中，54 个落在 `[0.8,1.2]` 外 | 同批样本中为 0 |
| 梯度 | 此项仅测试当前独立示例 | 离散分数、连续均值和尺度的梯度均有限且非零，各经过 1 次临时 Adam 更新 |

压力测试包含 20 个舍入到精确端点的动作。采样、临时梯度更新和固定默认参数执行均在独立合成测试中完成。[数值证据](../../results/workflow/chapter3-synthetic-action-audit/audit/synthetic_checks.json)

## 合成执行与参数扫描

在两类人造工单上固定正确部门，各扫 21 个预算值。两类工单分别需要 3 和 7 个工作单位。处理量取预算和工作量中的较小值，预算达到工作量后才算完成。共用评分为完成标记减去消耗成本。离散对照使用公开预算 7，两类均处理完成。该对照用于核对动作是否真正进入处理过程。

| 产物 | PNG | PDF |
| --- | --- | --- |
| 合成预算有效性 | [PNG](../../results/workflow/chapter3-synthetic-action-audit/plots/01_synthetic_budget_scan.png) | [PDF](../../results/workflow/chapter3-synthetic-action-audit/plots/01_synthetic_budget_scan.pdf) |
| 合成联合决策结构 | [PNG](../../results/workflow/chapter3-synthetic-action-audit/plots/02_synthetic_joint_action_flow.png) | [PDF](../../results/workflow/chapter3-synthetic-action-audit/plots/02_synthetic_joint_action_flow.pdf) |

[42 条扫描原始数据](../../results/workflow/chapter3-synthetic-action-audit/audit/synthetic_budget_scan.csv) · [既有方案 D 工单审查](office_scheme_d_hybrid_action.md)

这组结果验证了合成示例中的联合动作概率计算。若以工单继续比较联合与离散策略，应先校准实际工单处理预算和共用奖励，再验证训练与测试使用同一执行接口。原雷达的正式训练配置和性能结论仍为 BLOCKED。

```sh
run_dir=$(mktemp -d /tmp/chapter3-synthetic-audit.XXXXXXXX)
.venv/bin/python -B -m scripts.audit_chapter3_synthetic_actions "$run_dir/audit"
.venv/bin/python -B -m scripts.plot_chapter3_synthetic_actions "$run_dir/audit" "$run_dir/plots"
```
