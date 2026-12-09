# 方案 D · 连续参数优化与独立验证

**默认预算有可量化的提升空间。** 按方案 D 的模型，默认参数的期望每步奖励为 **0.6443**，理论最优为 **0.7314**，差值为 **0.0870**。本轮经验证集选出的联合 CPPO 在原测试集上平均获得 **0.5129**，Standard PPO 为 **0.6507**。两个种子能单独从调整预算获益，三个种子的联合决策净收益均为负。

## 各状态的理论最优

从 `task/office-scheme-d-hybrid-v2` 的 `54a1611` 延续原有 15 个类别与持续时间组合状态、转移、动作范围、工时分布及计分规则。每个类别的工时分布与持续时间无关，因此持续时间 1、2、3 共用同一个最优值。

| 状态类别 | 默认预算（分钟） | 理论最优（分钟） | 期望每步奖励可提升 |
| --- | ---: | ---: | ---: |
| 报销 | 10.71 | 13.43 | +0.1004 |
| 休假 | 6.81 | 8.74 | +0.1146 |
| 门禁 | 13.62 | 16.98 | +0.0875 |
| 合同 | 27.24 | 31.99 | +0.0445 |
| 账号 | 11.62 | 14.99 | +0.0883 |

在正确部门上，预算为 `b` 时的期望奖励是完成概率乘 0.7、预期完成比例乘 0.3，减去 `0.015b`。用三角分布的分段解析式求驻点并与各区间端点比较。各类正确部门的最优值都高于错误部门可得的最高奖励。五个类别等权取均值。计算只用类别分布，且与输入确定性分位数直接重算的奖励一致。[逐类理论数据](../../results/workflow/office-scheme-d-hybrid-v3/theoretical_optima.csv)

## 调整与独立验证

上一版对五类状态、三个种子的 15 个终点探索标准差中，6 个卡在下限 0.0498，2 个卡在上限 1.6487。对同一状态，保留的训练轨迹也显示出明显不同的采样离散程度。[上一版诊断](../../results/workflow/office-scheme-d-hybrid-v3/previous_exploration.csv)

两套配置都以所选部门的默认预算为连续头均值起点，采用部门条件化的连续均值。主网络学习率沿用 0.0001，连续头为 0.0003。探索标准差从 0.220 降至 0.035，第 2400 回合起固定为 0.035。固定 CNN 批归一化统计量，CNN 的权重继续训练。第一套延用联合概率比更新。第二套把连续头与离散头的裁剪项分开，连续头的优势用同一状态、同一部门下的实际奖励减去默认预算得分估计。反事实得分只用于训练阶段，环境奖励保持原定义。

每套配置使用三组原配对种子，从头训练 3000 回合、每回合 16 步、每 8 步更新。复用上一版相同配置的三组 Standard PPO 权重和部门固定预算。验证集种子 90623，191 条新轨迹共 3056 步。按三组配对收益中的最低值选配置，再以平均收益破同分。只对已锁定的配置和 Standard PPO 评价原测试集 90619。[预设协议](../../results/workflow/office-scheme-d-hybrid-v3/protocol.json) · [冻结选择记录](../../results/workflow/office-scheme-d-hybrid-v3/selection.json)

| 联合 CPPO 验证配置 | 相对 Standard PPO 的最低种子收益 | 平均配对收益 |
| --- | ---: | ---: |
| 联合概率比 + 衰减探索 | −0.3557 | −0.1416 |
| 分头更新 + 同动作默认预算参照（入选） | −0.2619 | −0.1513 |

## 原测试集结果

| 种子 | 联合 CPPO 每步奖励 | Standard PPO 每步奖励 | 保持离散动作时，学习预算减默认预算 |
| --- | ---: | ---: | ---: |
| 42 | 0.5835 | 0.6507 | +0.0356 |
| 43 | 0.5475 | 0.6507 | +0.0189 |
| 44 | 0.4078 | 0.6507 | −0.1401 |
| 均值 ± 样本标准差 | 0.5129 ± 0.0928 | 0.6507 ± 0.0000 | −0.0285 ± 0.0969 |

理论最优参数策略在同一批测试轨迹上实得 **0.7375**。入选 CPPO 比 Standard PPO 平均低 **0.1378**，按同一离散动作计分后，分解为离散选择 **−0.1093** 和预算 **−0.0285**。三个种子都选错了合同状态的部门，整体离散正确率为 **81.05%**。种子 44 还把门禁预算压到 **5.17 分钟**，低于所需工时下限 6 分钟。各类参数和对应部门都保存在原始表。

入选 CPPO 的近 100 回合平均采样奖励在第 1000 回合为 **0.6549**，末段回落到 **0.5275**。六组连续头均记录到有限梯度和 18000 次 Adam 更新，更新前概率比重算一致。缩小探索波动之后，预算仍可能接近均值头边界，也可能随种子大幅下调。两套配置同时用了多项稳定化设置，本轮仅能判断组合效果。4 项测试通过，6 份权重已重载，288000 步训练奖励和 27504 条验证记录已复算。

| 产物 | 文件 |
| --- | --- |
| 训练奖励收敛 | [PNG](../../results/workflow/office-scheme-d-hybrid-v3/plots/01_training_reward.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v3/plots/01_training_reward.pdf) |
| 状态参数对比 | [PNG](../../results/workflow/office-scheme-d-hybrid-v3/plots/02_state_parameters.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v3/plots/02_state_parameters.pdf) |
| 逐种子与理论奖励 | [PNG](../../results/workflow/office-scheme-d-hybrid-v3/plots/03_seed_performance.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v3/plots/03_seed_performance.pdf) |
| 统计与原始数据 | [结果](../../results/workflow/office-scheme-d-hybrid-v3/final/results.json) · [状态动作](../../results/workflow/office-scheme-d-hybrid-v3/final/state_parameters.csv) · [探索复算](../../results/workflow/office-scheme-d-hybrid-v3/final/exploration_diagnostics.csv) · [逐步测试](../../results/workflow/office-scheme-d-hybrid-v3/final/test_actions.npz) |
| 训练和验证记录 | [训练日志](../../results/workflow/office-scheme-d-hybrid-v3/run.log) · [测试日志](../../results/workflow/office-scheme-d-hybrid-v3/tests.log) · [权重与轨迹](../../results/workflow/office-scheme-d-hybrid-v3/validation_fits/) |

```sh
.venv/bin/python -B -m unittest discover -s tests -p 'test_office_scheme_d_hybrid_v3.py' -v
run_dir=$(mktemp -d /tmp/office-d-hybrid-v3.XXXXXXXX)
.venv/bin/python -B -m scripts.office_scheme_d_hybrid_v3 "$run_dir"
.venv/bin/python -B -m scripts.evaluate_office_scheme_d_hybrid_v3 "$run_dir"
.venv/bin/python -B -m scripts.plot_office_scheme_d_hybrid_v3 "$run_dir"
```
