# 方案 D · V6 收敛性与训练稳定性

**900～1500 回合的回落由学习到的连续参数退化解释。** 固定监测集上，五组 CPPO 的确定性策略选择全对，平均奖励却从 **0.6800** 降到 **0.5209**。将训练从 3000 延长到 6000 回合后，全新测试集上的 CPPO 平均奖励从 **0.6625** 降到 **0.6385**，同一测试集上的 Standard PPO 两个终点均为 **0.6443**。

## 固定条件

从 V5 的 `d3e3152` 延续方案 D 合成环境、状态与动作空间、CNN/Actor/Critic 结构、固定默认参数和奖励函数。CPPO 使用连续头学习率 0.0003、其余参数学习率 0.0001、离散与连续分头 PPO 裁剪、梯度阈值 0.5。Standard PPO 使用原配置。两种方法均每 8 步更新、小批量 8 步、3 个 PPO epoch，共训练 6000 回合，每回合 16 步。

原三对种子 `(42,1701)`、`(43,1702)`、`(44,1703)` 保留前 3000 回合训练轨迹和抽样流，增加 `(45,1704)`、`(46,1705)`。每 50 回合在固定监测集 90659 的 4096 步上记录确定性策略。训练结束后，只在预先固定的 3000 和 6000 回合检查点上评估旧测试集 90619（3056 步）和全新测试集 90671（8192 步）。[实验协议](../../results/workflow/office-scheme-d-hybrid-v6/protocol.json)

## 900～1500 回合的下跌

“采样奖励”是截至该检查点的最近 50 个训练回合的均值。“确定性奖励”在同一固定监测集上取概率最高的策略，再用连续头的均值确定参数。本轮保持训练模式下的原始抽样过程。

| 五组均值 | 第 900 回合 | 第 1500 回合 | 变化 |
| --- | ---: | ---: | ---: |
| CPPO 采样奖励 | 0.5927 | 0.5384 | −0.0542 |
| CPPO 确定性奖励 | 0.6800 | 0.5209 | −0.1590 |
| CPPO 固定相同策略后的参数收益 | +0.0376 | −0.1215 | −0.1590 |
| Standard PPO 采样奖励 | 0.5225 | 0.6010 | +0.0785 |
| Standard PPO 确定性奖励 | 0.5667 | 0.6211 | +0.0545 |

CPPO 在该区间全部 13 个检查点的策略选择正确率均为 **100%**。若把它的参数换回默认值，确定性奖励在整个区间都是 **0.6424**。其参数距离理论最优的期望奖励差从 **0.0516** 扩大到 **0.2116**。种子 44 的确定性奖励从 **0.6967** 跌至第 1450 回合的 **0.1532**。报销预留分钟从 **14.89** 降至 **3.98**，低于最低工作量 5 分钟。门禁从 **19.51** 降至 **4.96** 分钟，低于最低工作量 6 分钟。

用两个窗口内实际经历的训练步复算，先固定本步的确定性策略和参数，再依次加入离散采样、连续采样。五种子的同轨迹确定性训练得分下降 **0.1168**，离散采样贡献的变化为 **+0.0173**，连续采样贡献的变化为 **+0.0452**。两者合计抵消了约 **0.0626** 的下降。原三种子的监测奖励下降更明显，平均为 **0.2581**。这些分解区分了已学策略的退化与抽样效果，训练反事实沿用当时小批量的输出，监测评估使用推理模式。[逐种子分解](../../results/workflow/office-scheme-d-hybrid-v6/evaluation/phase_900_1500.csv) · [逐状态参数变化](../../results/workflow/office-scheme-d-hybrid-v6/evaluation/monitor_states.csv)

## 网络诊断

CPPO 从第 900 到 1500 回合，近 50 回合的平均更新内 KL 由 **0.0176** 升到 **0.0262**，裁剪前梯度范数由 **23.77** 降到 **20.25**，训练潜变量方差由 **0.7594** 升到 **0.8079**。网络图同时给出各状态的连续头均值和方差、采样预算的第 10 至第 90 百分位，以及梯度裁剪比例。CPPO 的 KL 包含离散和连续分布，Standard PPO 的 KL 对应离散分布。

以 900～1500 回合之间的 12 个相邻评估间隔为单位，CPPO 各种子中 KL 与确定性奖励变化的同期相关系数约在 **−0.26 到 +0.67**。梯度范数和探索方差的相关方向也因种子而异。确定性均值改变可以用计分复验解释这次下跌，现有记录只支持将 KL、梯度和方差用作诊断指标。[网络记录](../../results/workflow/office-scheme-d-hybrid-v6/evaluation/monitor_curves.csv) · [同期关联](../../results/workflow/office-scheme-d-hybrid-v6/evaluation/phase_indicator_association.csv)

## 3000 与 6000 回合

各项为五个种子的每步奖励。标准差按种子计算。

| 测试集 | 算法 | 3000 回合均值 ± 标准差 | 6000 回合均值 ± 标准差 | 最差种子 3000 → 6000 |
| --- | --- | ---: | ---: | ---: |
| 原测试集 | CPPO | 0.6678 ± 0.0745 | 0.6453 ± 0.0615 | 0.5348 → 0.5660 |
| 原测试集 | Standard PPO | 0.6507 ± 0.0000 | 0.6507 ± 0.0000 | 0.6507 → 0.6507 |
| 全新测试集 | CPPO | 0.6625 ± 0.0723 | 0.6385 ± 0.0635 | 0.5335 → 0.5529 |
| 全新测试集 | Standard PPO | 0.6443 ± 0.0000 | 0.6443 ± 0.0000 | 0.6443 → 0.6443 |

新测试集上，CPPO 相对 Standard PPO 的平均配对收益从 **+0.0182** 变为 **−0.0057**。延长训练的五组中，四组奖励下降，一组上升。种子 45 在 6000 回合仍把休假预算设为 **4.60 分钟**，低于理论最优 **8.74 分钟**。种子 46 把合同策略误选为 IT，奖励从 **0.6927** 降到 **0.5529**。第 6000 回合的平均连续参数独立收益仍为 **+0.0188**，策略选择正确率已由 **100%** 降到 **96.00%**。在固定监测集上，第 4000 回合起的确定性峰值到末点平均回落为 CPPO **0.0567**、Standard PPO **0.0000**。该指标记录恢复后的末点差距，完整曲线保留了期间的短时波动。[新旧测试原始评分](../../results/workflow/office-scheme-d-hybrid-v6/evaluation/test_metrics.csv) · [逐种子末点参数](../../results/workflow/office-scheme-d-hybrid-v6/evaluation/test_state_parameters.csv)

## 图表与证据

4 项预检通过。短跑逐项复现原 CPPO 和 Standard PPO 的训练更新。正式实验重载 40 个检查点，复算 960000 步训练记录。原三组的两种算法共 6 个第 3000 回合检查点，均逐字节复现归档训练前缀并匹配模型指纹。

| 产物 | 文件 |
| --- | --- |
| 训练和确定性奖励 | [PNG](../../results/workflow/office-scheme-d-hybrid-v6/plots/01_rewards.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v6/plots/01_rewards.pdf) |
| 离散和连续决策 | [PNG](../../results/workflow/office-scheme-d-hybrid-v6/plots/02_decision_components.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v6/plots/02_decision_components.pdf) |
| 网络训练诊断 | [PNG](../../results/workflow/office-scheme-d-hybrid-v6/plots/03_network_diagnostics.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v6/plots/03_network_diagnostics.pdf) |
| 跨种子和延长训练 | [PNG](../../results/workflow/office-scheme-d-hybrid-v6/plots/04_seed_stability.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v6/plots/04_seed_stability.pdf) |
| 实验资料 | [汇总](../../results/workflow/office-scheme-d-hybrid-v6/evaluation/summary.json) · [权重与训练原始数据](../../results/workflow/office-scheme-d-hybrid-v6/fits/) · [新测试轨迹](../../results/workflow/office-scheme-d-hybrid-v6/evaluation/fresh_test.npz) · [训练日志](../../results/workflow/office-scheme-d-hybrid-v6/run.log) · [测试日志](../../results/workflow/office-scheme-d-hybrid-v6/tests.log) |

```sh
.venv/bin/python -B -m unittest discover -s tests -p 'test_office_scheme_d_hybrid_v6.py' -v
run_dir=$(mktemp -d /tmp/office-d-hybrid-v6.XXXXXXXX)
.venv/bin/python -B -m scripts.office_scheme_d_hybrid_v6 "$run_dir" --workers 3
.venv/bin/python -B -m scripts.evaluate_office_scheme_d_hybrid_v6 "$run_dir"
.venv/bin/python -B -m scripts.plot_office_scheme_d_hybrid_v6 "$run_dir"
```
