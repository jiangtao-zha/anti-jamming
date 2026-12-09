# 方案 D · CPPO 训练策略单变量实验

**提高连续头学习率是本轮按验证规则入选的改动。** 在原测试集上，联合 CPPO 平均每步奖励比 V2 高 **0.0247**，比固定参数 Standard PPO 低 **0.0095**。两组种子超过默认参数，另一组出现明显的预算欠配。

## 实验控制

基于 V2 的 `54a1611`。保持五类状态、转移矩阵、动作范围、原有工时轨迹及奖励一致。四组都从 V2 对应种子的初始权重重新训练，复用三组训练轨迹、离散抽样序列和高斯噪声序列。每次训练 3000 回合，每回合 16 步，每 8 步更新，共 6000 次 PPO 更新及 18000 次 Adam 更新。V2 联合 CPPO 与 Standard PPO 的 6 组已存权重及训练日志直接复用。

| 改动 | 相对 V2 的唯一调整 |
| --- | --- |
| 连续头独立学习率 | 连续均值和对数标准差头用 0.0003，其余参数沿用 0.0001 |
| 探索方差衰减 | 保留学习到的高斯标准差，再乘以随进度从 1 降至 0.25 的因子。第 2400 回合后固定倍率 |
| 固定 CNN 批归一化统计量 | 从初始化起固定运行均值和方差。卷积参数和归一化的可训练权重继续更新 |
| 离散与连续分开裁剪 | 分别计算离散和连续的 PPO 裁剪项，使用同一优势并共用原有 Adam 更新次数 |

使用种子 90631 生成 191 条独立验证轨迹，共 3056 步。先比较相对 V2 同种子的验证奖励差，优先选最差配对收益最高的一组，同分时取平均收益较高的一组。只把锁定的组和两套固定对照送入原测试集 90619。[实验协议](../../results/workflow/office-scheme-d-hybrid-v4/protocol.json) · [配置冻结记录](../../results/workflow/office-scheme-d-hybrid-v4/selection.json)

## 独立验证结果

“参数收益”在完全相同的离散动作上，把学习预算替换为该动作的默认预算，计算两者的每步奖励差。“末段回落”是第 2000 回合起最高的 100 回合采样奖励减去最后 100 回合的采样奖励。奖励的离散程度为三组种子的样本标准差。

| 组别 | 奖励/步 | 相对 V2 的配对均值 | 最差配对收益 | 策略正确率 | 参数收益/步 | 末段回落 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 联合 CPPO | 0.6183 ± 0.0675 | — | — | 100.00% | −0.0347 | 0.0140 |
| Standard PPO | 0.6530 ± 0.0000 | — | — | 100.00% | 0.0000 | 0.0465 |
| 连续头独立学习率 | 0.6449 ± 0.0724 | +0.0265 | −0.0409 | 100.00% | −0.0081 | 0.0442 |
| 探索方差衰减 | 0.4843 ± 0.1468 | −0.1340 | −0.3776 | 100.00% | −0.1687 | 0.1114 |
| 固定 CNN 批归一化 | 0.5174 ± 0.2096 | −0.1010 | −0.3130 | 93.51% | −0.0999 | 0.0348 |
| 离散与连续分开裁剪 | 0.6416 ± 0.0511 | +0.0233 | −0.0695 | 100.00% | −0.0114 | 0.0532 |

- **学习率。** 验证均值和最差配对收益均为四组中最好。均值提升主要来自种子 42，其余两个种子略低于各自的 V2。它的绝对最低分为 0.5613，分开裁剪组为 0.6026。
- **探索衰减。** 实际采样标准差的跨种子均值由首 100 回合的 0.9093 降至末 100 回合的 0.2253。三组仍全部正确选策略，奖励损失可归到预算，末段回落也最大。
- **批归一化。** 固定初始化统计量后，种子 42 验证奖励升至 0.7015，种子 43 的策略正确率降至 80.53%，相同策略下的预算收益也降至 −0.2566。
- **分开裁剪。** 三组都学会了正确选择，验证奖励标准差降到 0.0511，为四种改动中最低。相对 V2 的末段采样回落仍增加了 0.0391。

## 原测试集与理论差距

| 种子 | 入选 CPPO | V2 联合 CPPO | Standard PPO | 入选 CPPO 相同策略下的参数收益 |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0.6919 | 0.5644 | 0.6507 | +0.0412 |
| 43 | 0.5459 | 0.5900 | 0.6507 | −0.1048 |
| 44 | 0.6859 | 0.6951 | 0.6507 | +0.0352 |
| 均值 ± 标准差 | 0.6412 ± 0.0826 | 0.6165 ± 0.0692 | 0.6507 ± 0.0000 | −0.0095 ± 0.0826 |

三种策略的原测试集选择正确率均为 100%。入选组完成率 **90.54%**，高于 V2 的 **87.28%** 和 Standard PPO 的 **80.30%**。当前奖励还计入预留成本，因此平均奖励仍低于 Standard PPO。种子 43 在报销状态给出 3.92 分钟，低于最低工作量 5 分钟。

由相同工时分布算得的理论最优期望奖励为 **0.7314**，默认值为 **0.6443**。理论最优参数策略在原测试集实得 **0.7375**。入选组预算到理论最优的绝对误差平均为 **3.76 分钟**，低于 V2 的 **4.13**，高于默认值的 **3.23**。误差只对策略选对的状态计算。五类状态的理论最优和入选组末点参数如下，各类别的三个持续时间共用对应预算。

| 状态 | 默认（分钟） | 理论最优（分钟） | 种子 42 | 种子 43 | 种子 44 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 报销 | 10.71 | 13.43 | 16.04 | 3.92 | 15.99 |
| 休假 | 6.81 | 8.74 | 10.49 | 10.81 | 6.89 |
| 门禁 | 13.62 | 16.98 | 13.93 | 19.62 | 17.83 |
| 合同 | 27.24 | 31.99 | 38.40 | 39.35 | 39.19 |
| 账号 | 11.62 | 14.99 | 17.83 | 17.85 | 17.81 |

## 结果与复现

6 项预检测试通过。带记录的 V2 短跑逐项复现了原流程。12 次新训练的权重全部重载核对，连同对照共复算 864000 步训练记录。结论限本次四个单变量设置及三组配对种子。

| 产物 | 文件 |
| --- | --- |
| 训练奖励曲线 | [PNG](../../results/workflow/office-scheme-d-hybrid-v4/plots/01_training_reward.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v4/plots/01_training_reward.pdf) |
| 单变量对比 | [PNG](../../results/workflow/office-scheme-d-hybrid-v4/plots/02_ablation_comparison.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v4/plots/02_ablation_comparison.pdf) |
| 五类参数决策 | [PNG](../../results/workflow/office-scheme-d-hybrid-v4/plots/03_state_parameters.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v4/plots/03_state_parameters.pdf) |
| 评估数据 | [验证分数](../../results/workflow/office-scheme-d-hybrid-v4/evaluation/validation_metrics.csv) · [验证逐状态](../../results/workflow/office-scheme-d-hybrid-v4/evaluation/validation_state_parameters.csv) · [测试分数](../../results/workflow/office-scheme-d-hybrid-v4/evaluation/test_metrics.csv) · [测试逐状态](../../results/workflow/office-scheme-d-hybrid-v4/evaluation/test_state_parameters.csv) · [理论值](../../results/workflow/office-scheme-d-hybrid-v4/theoretical_optima.csv) |
| 复验证据 | [全部新权重](../../results/workflow/office-scheme-d-hybrid-v4/fits/) · [训练日志](../../results/workflow/office-scheme-d-hybrid-v4/run.log) · [测试日志](../../results/workflow/office-scheme-d-hybrid-v4/tests.log) · [更新复算](../../results/workflow/office-scheme-d-hybrid-v4/evaluation/training_verification.csv) |

```sh
.venv/bin/python -B -m unittest discover -s tests -p 'test_office_scheme_d_hybrid_v4.py' -v
run_dir=$(mktemp -d /tmp/office-d-hybrid-v4.XXXXXXXX)
.venv/bin/python -B -m scripts.office_scheme_d_hybrid_v4 "$run_dir" --workers 3
.venv/bin/python -B -m scripts.evaluate_office_scheme_d_hybrid_v4 "$run_dir"
.venv/bin/python -B -m scripts.plot_office_scheme_d_hybrid_v4 "$run_dir"
```
