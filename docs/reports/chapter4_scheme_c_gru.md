# 第四章 · 方案 C 工单时序补偿

在完整缺测时，任务感知 GRU 把缺测步正确率从零填充的 **20.81%** 提到 **49.81%**，收回约四成完整观测缺口。它在同一指标上平均超过上一帧填充 **1.49 ± 3.85 个百分点**，三组种子中只有一组领先。现有证据支持它相对于零填充和普通 GRU 的收益，尚不足以确认相对于简单历史规则的稳定优势。

## 实验设置

- 沿用第三章方案 C。当前类别持续时间封顶为 3，对应切换概率为 1/6、1/4 和 5/12。切换目标在其余四类中均匀抽取。
- 冻结并重载第三章 1000 回合、每 8 步更新的三个 CPPO 权重。GRU 使用前 8 个位置的有效 CNN 特征。普通 GRU 最小化特征 MSE，在两种观测条件下共用权重。任务感知 GRU 分别最小化 MSE 加正确部门交叉熵，冻结的 CPPO 网络只提供梯度到待补偿的特征。
- 解析法在同样的 8 步窗口内过滤 15 个类别与年龄联合状态，以类别后验的加权原型补特征。所有补偿方法复用同一个冻结决策网络。部分缺测允许决策网络读取当前类别。完整缺测将当前类别编码置零。缺失的真实特征及完整缺测时隐藏的类别仅用于训练标签与离线评价。补偿器在两种模式下均读取历史正常帧。
- 每组独立抽取 100 条 GRU 训练和 80 条验证轨迹，按验证损失选权重。逐项复核第三章原始 192 条留出轨迹后，按类别序列去重规则排除与 CPPO 训练序列偶合的 1 条（留出种子 9103、回合索引 48）。剩余 191 条为共同测试集。每种条件叠加 5 份配对掩码，得到 10%、30%、50% 的精确缺测比例。每种比例覆盖随机缺测和 1、2、4、8 步连续缺测，另保留 0% 对照。
- 每个随机种子先对 15 种非零缺测条件等权平均。均值和样本标准差按 3 个配对种子计算。五份掩码共享 191 条轨迹。下列百分比为正确派单的比例，完整观测参照在被遮蔽的同一位置上评分。

## 主要结果

| 方法 | 部分缺测 · 整体 | 部分缺测 · 缺测步 | 完整缺测 · 整体 | 完整缺测 · 缺测步 | 完整缺测 · 切换缺测步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整观测 CPPO | 93.42% | 93.56% | 93.42% | 93.56% | 93.31% |
| 零填充 | 83.55% | 60.58% | 71.62% | 20.81% | 20.63% |
| 上一有效帧 | 80.85% | 52.38% | 79.51% | 48.33% | 6.76% |
| 普通 GRU | 79.96% | 49.18% | 78.56% | 44.94% | 9.17% |
| 任务感知 GRU | 81.71% | 55.22% | 79.96% | 49.81% | 6.23% |
| 方案 C 解析预测 | 79.38% | 47.73% | 79.30% | 47.45% | 8.16% |

| CPPO 初始化种子 / GRU 种子 | 完整观测整体正确率 | 完整缺测步 · 上一帧 | 完整缺测步 · 任务感知 GRU | 完整缺测步 · 解析预测 |
| --- | ---: | ---: | ---: | ---: |
| 42 / 41017 | 100.00% | 50.48% | 49.42% | 49.10% |
| 43 / 41959 | 100.00% | 50.63% | 50.24% | 49.62% |
| 44 / 42863 | 80.27% | 43.88% | 49.79% | 43.64% |

- **训练与恢复。** 三组任务感知 GRU 的最佳验证权重落在第 31–39 轮，普通 GRU 在第 47–48 轮，接近 48 轮上限。完整缺测时，任务感知 GRU 相对普通 GRU 的配对收益是 **4.87 ± 1.71 个百分点**，相对解析填充是 **2.36 ± 3.28 个百分点**。部分类别可见时，零填充的缺测步均值比任务感知 GRU 高 5.36 个百分点。该工单基准的原型由类别确定，当前类别可见时可通过已知映射直接重建对应 CNN 特征。
- **缺测边界。** 完整缺测时，任务感知 GRU 在随机、连续 1、2、4、8 步的缺测步正确率分别为 **58.43%、65.84%、55.17%、40.06%、29.57%**。连续 4、8 步的上一帧填充分别为 40.41% 和 30.04%。对五种机制平均后，缺测比例由 10% 增至 50% 时，任务感知 GRU 从 52.38% 降至 47.28%。
- **切换失误。** 完整缺测时，任务感知 GRU 在类别持续步正确率为 70.23%，切换缺测步为 6.23%。每组共有 9,053 个「本步切换且缺测，上一步有效」的评测事件，三组任务感知 GRU 在这些位置都选择了上一类别对应的部门。持续性提供了恢复信号，突然切换时也带来了明显的滞后。
- **持续时间线索。** 固定最近类别、间隔和有效帧数量，改变历史末尾的持续长度。间隔 1 步时，延长可见持续长度使解析预测的持续性投影下降 0.25。普通 GRU 平均上升 0.053，完整缺测的任务感知 GRU 平均下降 0.016。任务感知 GRU 表现出较弱的同向响应。解析法使用更早观测推断年龄后，类别预测交叉熵从 1.282 降至 1.270，类别预测正确率只从 50.70% 升至 50.75%。
- **特征误差与决策。** 完整缺测下，解析法的缺测特征 MSE 最低（2.547），其正确率为 47.45%。任务感知 GRU 的 MSE 为 3.228，普通 GRU 为 3.025，前者的决策正确率更高。冻结策略对特征误差的方向敏感，单独追求低 MSE 容易保留错误的贪婪动作。

这组证据说明，历史特征在当前信号和类别都不可见时能减少部分决策损失。收益依赖缺测长度和状态是否切换。下一步可把类别查表作为部分缺测的强对照，并在完整缺测中验证将类别后验概率用于校准决策是否比填入均值特征更稳健。应保留切换步和长段缺测的单独验收。结论限定于方案 C 的合成工单仿真。

## 图表和复现

| 图表 | PNG | PDF |
| --- | --- | --- |
| GRU 学习曲线 | [PNG](../../results/chapter4/scheme_c/formal/plots/01_training_curves.png) | [PDF](../../results/chapter4/scheme_c/formal/plots/01_training_curves.pdf) |
| 方法性能对比 | [PNG](../../results/chapter4/scheme_c/formal/plots/02_method_accuracy.png) | [PDF](../../results/chapter4/scheme_c/formal/plots/02_method_accuracy.pdf) |
| 缺测比例和时长 | [PNG](../../results/chapter4/scheme_c/formal/plots/03_rate_and_burst.png) | [PDF](../../results/chapter4/scheme_c/formal/plots/03_rate_and_burst.pdf) |
| 类别切换 | [PNG](../../results/chapter4/scheme_c/formal/plots/04_switch_accuracy.png) | [PDF](../../results/chapter4/scheme_c/formal/plots/04_switch_accuracy.pdf) |
| 特征误差与正确率 | [PNG](../../results/chapter4/scheme_c/formal/plots/05_feature_error_vs_accuracy.png) | [PDF](../../results/chapter4/scheme_c/formal/plots/05_feature_error_vs_accuracy.pdf) |
| 持续时间线索探针 | [PNG](../../results/chapter4/scheme_c/formal/plots/06_duration_probe.png) | [PDF](../../results/chapter4/scheme_c/formal/plots/06_duration_probe.pdf) |

[实验配置](../../results/chapter4/scheme_c/formal/config.json) · [运行日志](../../results/chapter4/scheme_c/training.log) · [逐种子逐条件数据](../../results/chapter4/scheme_c/formal/metrics_by_seed.csv) · [配对差及标准差](../../results/chapter4/scheme_c/formal/paired.csv) · [轨迹、掩码、逐步记录及权重](../../results/chapter4/scheme_c/formal) · [确定性验收](../../results/chapter4/scheme_c/formal/verification.json)

九次 GRU 拟合与评测耗时 36.55 秒。16 项 Chapter 4 回归测试通过。小测与正式重载复算通过，逐项验证源权重、数据集合、掩码、预测、检查点选择和 0% 缺测一致性。

```sh
archive=results/chapter4/scheme_c/formal
.venv/bin/python -B -m unittest discover -s tests -p 'test_chapter4*.py'
.venv/bin/python -B -m scripts.chapter4.verify_scheme_c "$archive"

replay_dir=$(mktemp -d /tmp/office-scheme-c-gru.XXXXXXXX)
.venv/bin/python -B -m scripts.chapter4.scheme_c --profile formal --output-dir "$replay_dir"
.venv/bin/python -B -m scripts.chapter4.verify_scheme_c "$replay_dir"
.venv/bin/python -B -m scripts.chapter4.plot_scheme_c "$replay_dir" --output-dir "$replay_dir/plots"
```
