# 第四章 · 方案 D、E 动态与 GRU 补偿

**D 支持用当前 GRU 验证持续时间和转移方向带来的决策收益。E 的短历史预测空间更大，适合检验模型能否学会二阶方向规律。** 两个方案均通过概率核验及三组冻结 CPPO 权重的复算。

## 1. 转移统计与历史预测

C 沿用对称的持续时间模型。D 的状态为「类别、持续年龄」，年龄封顶为 3。发生切换时沿类别循环前进的概率为 90%。E 的状态为「类别、上一方向」，方向取 −1、0、+1。只有上一时刻已经移动时才以 80% 的概率沿原方向继续。

按给定的小数原样构建转移矩阵。数值求解和平衡公式独立核对，三个矩阵的行和均为 1，五类平稳占比均为 20%。D 的平稳切换率为 $1/(1+0.95+0.95^2/0.65241)$，E 为 $0.0857/(0.0857+0.20)$。长期样本每个环境有 262,144 个测试步，另有独立轨迹拟合历史频数表。

| 环境 | 理论切换率 | 长轨迹实测切换率 | 实测持续 ≤2 步的比例 | 理论下一类正确率 · 1 / 2 / 3 步历史 | 轨迹实测 · 1 / 2 / 3 步历史 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | 30.00000% | 30.06% | 37.37% | 70.00 / 70.00 / 70.00% | 69.94 / 69.94 / 69.94% |
| D | 30.00001% | 29.96% | 9.80% | 70.00 / 70.00 / 79.94% | 70.04 / 70.04 / 79.85% |
| E | 29.99650% | 30.06% | 81.78% | 70.00 / 88.00 / 88.00% | 69.95 / 87.99 / 87.99% |

“轨迹实测”使用已知概率过滤器，在相同目标位置评分。用独立轨迹拟合的频数法得到近似结果。C 用三步历史可将理论交叉熵从 1.027 降到 0.997，最优类别仍为最新类别。D 连续看到三张同类工单时，下一类最可能是循环后继，概率为 58.72%，保持为 34.76%。E 看到最近两类不同时，最可能沿观察到的方向继续，概率为 80%。

## 2. 冻结 CPPO 的缺测对照

冻结第三章三组 1000 回合、每 8 步更新的 CPPO，复用上一轮 GRU 的 8 步窗口、32 隐藏单元、学习率 0.002、批量 256、最多 48 轮及验证集早停。每个环境 9 次拟合。每个拟合用各自独立的 100 条训练轨迹与 80 条验证轨迹，同环境各策略共用 191 条留出轨迹和五份掩码。D、E 的掩码与上一轮 C 逐项相同，覆盖随机缺测及连续 1、2、4、8 步，实际比例为 10%、30%、50%。0% 缺测时，各补偿方法与完整观测决策逐步一致。

短回合以均匀类别重置，D 从年龄 1 开始，E 从上一方向 0 开始。16 步回合的留出切换率分别为 D 26.98%、E 23.84%，与平稳长轨迹的统计口径不同。训练、验证及测试使用独立随机流。保留自然重复的类别序列，E 的留出集中有约 30.37% 的回合完整保持同类。

每个种子先对 15 个非零缺测条件等权平均。下表为三个种子的均值，切换步排除回合首步。解析法按可见历史过滤联合状态，再将类别后验加权为 CNN 特征，复用同一个冻结策略。

| 补偿方法 | D 部分缺测步 | D 完整缺测步 | D 完整缺测切换步 | E 部分缺测步 | E 完整缺测步 | E 完整缺测切换步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 完整观测 CPPO | 93.68% | 93.68% | 93.82% | 93.03% | 93.03% | 93.10% |
| 零填充 | 61.14% | 21.49% | 21.06% | 62.25% | 21.95% | 21.05% |
| 上一有效帧 | 49.88% | 45.86% | 2.87% | 66.24% | 62.21% | 3.32% |
| 普通 GRU | 59.87% | 55.41% | 29.86% | 65.09% | 60.94% | 8.54% |
| 任务感知 GRU | 71.23% | 66.41% | 55.40% | 73.65% | 68.56% | 22.47% |
| 解析历史预测 | 63.87% | 63.77% | 62.05% | 69.27% | 69.26% | 48.81% |

| 任务感知 GRU 相对上一有效帧 · 完整缺测 | D 配对差 | E 配对差 |
| --- | ---: | ---: |
| 全部缺测步 | +20.55 ± 4.43 个百分点，3/3 提高 | +6.36 ± 5.67 个百分点，3/3 提高 |
| 切换缺测步 | +52.52 ± 2.84 个百分点，3/3 提高 | +19.15 ± 10.29 个百分点，3/3 提高 |
| 连续 8 步缺测 | +34.32 ± 0.52 个百分点，3/3 提高 | +3.48 ± 6.13 个百分点，2/3 提高 |

- **D 的收益较稳定。** 普通 GRU 在完整缺测步也有 +9.55 ± 2.34 个百分点的配对改善，三个种子均提高。任务感知 GRU 在 8 步连续缺测时达到 57.07%，上一帧为 22.75%。解析法在切换缺测步仍高于任务感知 GRU。
- **E 揭示尚未学到的方向线索。** 普通 GRU 的完整缺测步准确率在三个种子上都低于上一帧。任务感知 GRU 整体有收益，连续 8 步时的提升集中在一个种子。对「上一帧可见且解析后验严格倾向离开当前类别」的 6,450 个配对评测位置，解析法的正确率为 71.76%，任务感知 GRU 为 44.79%。这说明可见历史提供了可用的方向信号，现有 GRU 仅利用了其中一部分。
- **适用条件。** D 的陡峭年龄阈值和 90% 循环方向突出持续时间与方向的信号，适合检验当前方法的效果。E 的连续定向切换与较长的静止段并存，适合检验模型是否学会跟随方向。两者各自适用于具备相应业务规律的工单阶段。三个种子能显示配对方向的一致性，结论限于既定预算和合成工单。

## 3. 图、数据和复现

| 图表 | PNG | PDF |
| --- | --- | --- |
| 转移模式和持续长度 | [PNG](../../results/chapter4/office_d_e/plots/01_dynamics_patterns.png) | [PDF](../../results/chapter4/office_d_e/plots/01_dynamics_patterns.pdf) |
| 历史对下一类别预测的影响 | [PNG](../../results/chapter4/office_d_e/plots/02_history_prediction.png) | [PDF](../../results/chapter4/office_d_e/plots/02_history_prediction.pdf) |
| 缺测步策略对比 | [PNG](../../results/chapter4/office_d_e/plots/03_missing_step_accuracy.png) | [PDF](../../results/chapter4/office_d_e/plots/03_missing_step_accuracy.pdf) |
| 切换与连续缺测 | [PNG](../../results/chapter4/office_d_e/plots/04_switch_and_burst8.png) | [PDF](../../results/chapter4/office_d_e/plots/04_switch_and_burst8.pdf) |
| 逐种子与上一帧配对差 | [PNG](../../results/chapter4/office_d_e/plots/05_paired_vs_last_frame.png) | [PDF](../../results/chapter4/office_d_e/plots/05_paired_vs_last_frame.pdf) |
| D / E 训练曲线 | [D](../../results/chapter4/office_d_e/plots/D/01_training_curves.png) · [E](../../results/chapter4/office_d_e/plots/E/01_training_curves.png) | [D](../../results/chapter4/office_d_e/plots/D/01_training_curves.pdf) · [E](../../results/chapter4/office_d_e/plots/E/01_training_curves.pdf) |

[D/E 配置](../../results/chapter4/office_d_e/formal/config.json) · [状态矩阵与稳态](../../results/chapter4/office_d_e/dynamics/dynamics.json) · [原始状态轨迹](../../results/chapter4/office_d_e/dynamics/stationary_states.npz) · [D 的逐种子与逐步数据、权重](../../results/chapter4/office_d_e/formal/D) · [E 的逐种子与逐步数据、权重](../../results/chapter4/office_d_e/formal/E) · [训练日志](../../results/chapter4/office_d_e/training.log) · [重载验证报告](../../results/chapter4/office_d_e/formal/verification.json)

18 次拟合和正式评测耗时 76.75 秒。21 项回归测试通过，正式验证复算了 C/D/E 的长轨迹和 D/E 的六组环境与种子组合，并核对了全部 18 个 GRU 权重的验证集选择。沿用的方案 C 原始结果也通过了回归复算。

```sh
archive=results/chapter4/office_d_e
.venv/bin/python -B -m unittest discover -s tests -p 'test_chapter4*.py'
.venv/bin/python -B -m scripts.chapter4.scheme_de verify "$archive/formal" --dynamics "$archive/dynamics"

replay_dir=$(mktemp -d /tmp/office-de.XXXXXXXX)
.venv/bin/python -B -m scripts.chapter4.office_dynamics_de "$replay_dir/dynamics"
.venv/bin/python -B -m scripts.chapter4.scheme_de run --profile formal "$replay_dir/formal"
.venv/bin/python -B -m scripts.chapter4.scheme_de verify "$replay_dir/formal" --dynamics "$replay_dir/dynamics"
.venv/bin/python -B -m scripts.chapter4.plot_scheme_de "$replay_dir/dynamics" "$replay_dir/formal" "$replay_dir/plots"
```
