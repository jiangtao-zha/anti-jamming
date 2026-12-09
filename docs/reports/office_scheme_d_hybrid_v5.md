# 方案 D · V5 训练稳定性研究

**保留连续头学习率 0.0003 与分头 PPO 裁剪的组合。** 组合在独立验证集上同时提高了平均奖励和最差种子表现。最终测试中，三个种子的平均每步奖励为 **0.7019 ± 0.0074**，固定参数 Standard PPO 为 **0.6507 ± 0.0000**。固定同一离散选择后，连续参数的配对收益为 **+0.0512 ± 0.0074**。

## 组合验证

从 V4 的 `b79aa23` 延续原方案 D 合成环境、五类状态、转移、奖励及默认参数。原配对种子为 `(42,1701)`、`(43,1702)`、`(44,1703)`。所有新训练从相同 V4 初始权重起跑，使用同样的训练轨迹、抽样随机流及 3000 回合。每回合 16 步，每次训练 48000 步。V4 的两个单项和固定参数 Standard PPO 共 9 组权重直接重载。

使用种子 90647 的 191 条独立验证轨迹。组合的均值及最差种子分别以两个单项中的较高值为门槛，两项均达到且至少提高一项才替代 V4 基准。组合通过后，四项稳定性改动均在该组合上分别测试。最终筛选保留组合为候选，先要求验证平均奖励至少达到组合，再按最差种子、均值和标准差排序。[实验协议](../../results/workflow/office-scheme-d-hybrid-v5/protocol.json) · [组合门槛与实测](../../results/workflow/office-scheme-d-hybrid-v5/combination_gate.json) · [配置锁定](../../results/workflow/office-scheme-d-hybrid-v5/selection.json)

| 验证组别 | 平均奖励 ± 样本标准差 | 最差种子 |
| --- | ---: | ---: |
| V4 连续头学习率 | 0.6384 ± 0.0726 | 0.5546 |
| V4 分头裁剪 | 0.6350 ± 0.0537 | 0.5928 |
| 固定参数 Standard PPO | 0.6421 ± 0.0000 | 0.6421 |
| 组合 CPPO | **0.6948 ± 0.0070** | **0.6883** |

## 四项稳定性对照

“后期回落”从第 2000 回合起，按每 100 回合采样奖励窗口比较最高值与最终值。“参数独立收益”在同一条轨迹、同一离散策略上替换默认参数，再比较每步奖励。

| 相对组合的唯一改动 | 验证奖励 ± 标准差 | 最差种子 | 平均后期回落 | 参数独立收益/步 |
| --- | ---: | ---: | ---: | ---: |
| 无额外改动 | **0.6948 ± 0.0070** | **0.6883** | **0.0000** | **+0.0528** |
| 每次收集 8 → 16 步 | 0.4507 ± 0.1895 | 0.2392 | 0.0350 | −0.0427 |
| 联合 KL 软惩罚，权重 0.5 | 0.6565 ± 0.0515 | 0.6014 | 0.0235 | +0.0144 |
| 主网与连续头学习率线性衰减至初值的 20% | 0.6129 ± 0.1628 | 0.4251 | 0.0359 | −0.0292 |
| 现有梯度裁剪阈值 0.5 → 0.25 | 0.6434 ± 0.0637 | 0.5705 | 0.0135 | +0.0388 |

- **样本量。** 保持 8 步小批量和原 3 个 PPO epoch，以同一组 8 步样本计算批归一化。加长轨迹批次后，PPO 更新从 6000 变成 3000 次，Adam 仍为 18000 次。验证策略正确率均值由 100% 降到 80.14%，最低种子为 59.95%。
- **KL。** 在训练损失中加入旧策略到当前策略的分类分布和潜变量高斯分布 KL。训练测得平均 KL 由 0.0200 降至 0.0075，验证奖励和最差种子仍低于组合。
- **学习率衰减。** 两个学习率保持原比例，末点为 0.00002 与 0.00006。种子 43 的连续参数独立收益为 −0.2170，拉低了平均奖励。
- **梯度裁剪。** 每次 Adam 更新仍调用原有的全局范数裁剪一次。组合和收紧阈值后的裁剪比例分别为 99.97% 和 99.99%。收紧组的三个种子预算收益均为正，其中一个种子的离散策略正确率降至 79.48%。

组合的三个种子都在最后一个 100 回合窗口达到各自第 2000 回合以后的采样奖励最高值。其首末 100 回合平均采样奖励从 **0.1915** 升到 **0.6406**。曲线保留了早期和中期波动。[逐种子验证](../../results/workflow/office-scheme-d-hybrid-v5/evaluation/stability_by_seed.csv) · [KL 与梯度记录](../../results/workflow/office-scheme-d-hybrid-v5/evaluation/optimizer_diagnostics.csv)

## 锁定配置的原测试结果

锁定配置为连续头学习率 0.0003、主网学习率 0.0001、分头 PPO 裁剪、每次收集 8 步、KL 权重 0、梯度阈值 0.5。原测试种子 90619 的 3056 步仅用于锁定组合和固定 Standard PPO 的最终评价。

| 种子 | 组合 CPPO 奖励/步 | Standard PPO 奖励/步 | 同策略下连续参数收益/步 |
| --- | ---: | ---: | ---: |
| 42 | 0.7011 | 0.6507 | +0.0504 |
| 43 | 0.6950 | 0.6507 | +0.0442 |
| 44 | 0.7096 | 0.6507 | +0.0589 |
| 均值 ± 样本标准差 | 0.7019 ± 0.0074 | 0.6507 ± 0.0000 | +0.0512 ± 0.0074 |

两个策略的离散正确率均为 **100%**。组合的完成率为 **99.98%**，Standard PPO 为 **80.30%**。计入预留成本后，三组连续参数依然各自带来正收益。同一测试样本上的理论参数策略奖励为 **0.7375**。组合与其相差 **0.0356** 奖励/步，预算距理论最优的绝对误差平均为 **3.02 分钟**，固定默认值为 **3.23 分钟**。

| 状态 | 默认分钟 | 理论最优分钟 | 种子 42 | 种子 43 | 种子 44 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 报销 | 10.71 | 13.43 | 16.09 | 16.09 | 15.77 |
| 休假 | 6.81 | 8.74 | 10.80 | 10.67 | 9.52 |
| 门禁 | 13.62 | 16.98 | 19.59 | 19.62 | 19.34 |
| 合同 | 27.24 | 31.99 | 39.01 | 39.30 | 39.01 |
| 账号 | 11.62 | 14.99 | 16.04 | 17.84 | 14.98 |

合同状态仍是预算过量最明显的类别。三组分别预留约 39 分钟，理论最优约为 32 分钟。结论限当前方案 D、预算成本和这三组配对种子。[逐种子测试](../../results/workflow/office-scheme-d-hybrid-v5/evaluation/test_metrics.csv) · [测试状态参数](../../results/workflow/office-scheme-d-hybrid-v5/evaluation/test_state_parameters.csv)

## 图表与复现

6 项预检通过，新循环对 V4 两个单项的短跑逐项复现。正式阶段保存 15 组新权重，连同 9 组归档对照逐一重载，并复算 **1,152,000** 步训练记录。

| 产物 | 文件 |
| --- | --- |
| 训练奖励曲线 | [PNG](../../results/workflow/office-scheme-d-hybrid-v5/plots/01_training_reward.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v5/plots/01_training_reward.pdf) |
| 稳定性对比 | [PNG](../../results/workflow/office-scheme-d-hybrid-v5/plots/02_stability.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v5/plots/02_stability.pdf) |
| 最终参数和奖励 | [PNG](../../results/workflow/office-scheme-d-hybrid-v5/plots/03_final_parameters.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v5/plots/03_final_parameters.pdf) |
| 原始证据 | [汇总](../../results/workflow/office-scheme-d-hybrid-v5/evaluation/summary.json) · [新权重与逐步数据](../../results/workflow/office-scheme-d-hybrid-v5/fits/) · [训练日志](../../results/workflow/office-scheme-d-hybrid-v5/run.log) · [测试日志](../../results/workflow/office-scheme-d-hybrid-v5/tests.log) |

```sh
.venv/bin/python -B -m unittest discover -s tests -p 'test_office_scheme_d_hybrid_v5.py' -v
run_dir=$(mktemp -d /tmp/office-d-hybrid-v5.XXXXXXXX)
.venv/bin/python -B -m scripts.office_scheme_d_hybrid_v5 "$run_dir" --workers 3
.venv/bin/python -B -m scripts.evaluate_office_scheme_d_hybrid_v5 "$run_dir"
.venv/bin/python -B -m scripts.plot_office_scheme_d_hybrid_v5 "$run_dir"
```
