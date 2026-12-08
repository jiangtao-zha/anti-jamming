# 第三章补充验证 · 方案 D 的更新间隔对照

**方案 D 当前优先推荐 CPPO 每 32 步更新、训练 3000 回合。** 在本轮设置中，这组的整体正确率最高，为 **87.85%**，三组中有两组正确派发全部五类。第三组仍为 63.55%，五类完整学习尚未跨三组稳定复现。

## 实验配置与更新边界

固定方案 D、三组初始化与轨迹种子 `(42,1701)`、`(43,1702)`、`(44,1703)`，沿用原 PPO 配置。两种算法在同组种子下共享环境轨迹和逐步抽样随机数，三种更新间隔使用同一数据流。每次拟合 3000 回合、每回合 16 步，共 48,000 个交互步。小批量保持 8，每次 PPO 更新仍做 3 个 epoch。测试集沿用 191 回合、3,056 步，其中 773 步发生类别切换。

在 1000、2000、3000 回合比较训练末 100 回合的采样奖励和固定测试集的贪婪正确率。自第 1000 回合起每隔 250 回合保存一次五类工单的策略概率，训练期间不以测试成绩选择权重。正式归档包含 18 份第 3000 回合权重。8 步组的六次拟合均重现原有前 2000 回合的轨迹、动作、奖励及更新记录，第 1000 和 2000 回合的权重指纹一致。

| 更新间隔 | 每次拟合的 PPO 更新 | 每次拟合的 Adam 更新 | 处理方式 |
| --- | ---: | ---: | --- |
| 8 步 | 6000 | 18,000 | 3000 次同回合中点截断使用下一步价值作续值。回合终止时续值为零。 |
| 16 步 | 3000 | 18,000 | 每批恰好一个完整回合。 |
| 32 步 | 1500 | 18,000 | 每批两个完整回合，共 1500 个批内终止。终止标记阻断回报及 GAE 的跨回合递推。 |

32 步批次仍统一做批内优势归一化。边界测试直接捕获 PPO 的价值训练目标，验证第二回合奖励变化不会传入第一回合的价值目标，并验证中点续值只加一次。小测、正式重载和逐步计数复算均通过。

## 预算、正确率与后期变化

正确率为三组种子的均值 ± 样本标准差，`pp` 表示百分点。

| 算法 | 间隔 | 1000 回合 | 2000 回合 | 3000 回合 | 3000 回合切换步 | 3000 回合五类全对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPPO | 8 | 78.77% ± 0.49 pp | 85.75% ± 12.34 pp | 72.50% ± 23.85 pp | 72.83% ± 23.56 pp | 1/3 |
| CPPO | 16 | 66.23% ± 24.08 pp | 41.42% ± 19.91 pp | 40.60% ± 1.76 pp | 40.58% ± 1.20 pp | 0/3 |
| CPPO | 32 | 79.44% ± 21.41 pp | 74.27% ± 11.75 pp | 87.85% ± 21.05 pp | 87.67% ± 21.36 pp | 2/3 |
| Standard PPO | 8 | 60.68% ± 21.60 pp | 73.45% ± 13.17 pp | 66.47% ± 12.66 pp | 66.88% ± 12.69 pp | 0/3 |
| Standard PPO | 16 | 67.77% ± 9.09 pp | 55.66% ± 13.66 pp | 55.62% ± 12.05 pp | 54.89% ± 11.87 pp | 0/3 |
| Standard PPO | 32 | 65.67% ± 14.57 pp | 58.30% ± 20.39 pp | 79.44% ± 21.41 pp | 79.56% ± 21.48 pp | 1/3 |

| 更新间隔 | CPPO 末 100 回合奖励 · 1000 / 2000 / 3000 | Standard PPO 末 100 回合奖励 · 1000 / 2000 / 3000 |
| --- | --- | --- |
| 8 步 | 0.783 / 0.878 / 0.743 | 0.601 / 0.779 / 0.692 |
| 16 步 | 0.596 / 0.381 / 0.435 | 0.586 / 0.532 / 0.532 |
| 32 步 | 0.734 / 0.633 / 0.780 | 0.658 / 0.606 / 0.790 |

后期退化按第 2000 回合起每 250 回合的已记录峰值与最终点的差衡量。

- **8 步组出现明显回退。** CPPO 种子 42 和 44 分别在第 2500、2250 回合达到 100% 正确率，末点降到 60.11% 和 57.40%。8 步 CPPO 的整体均值比同组第 2000 回合低 13.25 个百分点。Standard PPO 有两组低于各自的后期峰值。
- **16 步组整体较弱。** CPPO 的三组末点均只有五类中的两类正确。种子 44 在第 2250 回合曾达到 82.49%，末点为 39.30%。Standard PPO 有一组下降。
- **32 步组末点表现最好。** CPPO 末点三组为 100%、100%、63.55%。种子 44 在第 1000、1250 回合曾五类全对，末点错分门禁和合同类。Standard PPO 三组为 81.05%、100%、57.26%。两种算法的各组种子均在末点达到或持平第 2000 回合以来的已记录峰值，期间仍有波动。CPPO 的 32 步组总体最高，种子差异依然较大。这些记录支持优先用 32 步、3000 回合做方案 D 的后续完整观测基线验证。

六种配置共训练 18 次，耗时 353.47 秒，逐步日志确认所有间隔的 Adam 更新数相同。间隔改变每次 PPO 更新使用的经验数量、优势归一化范围和中途截断位置。

## 图表与复现

| 图表 | PNG | PDF |
| --- | --- | --- |
| 奖励曲线 | [PNG](../../results/workflow/office-d-3000-001/plots/01_training_by_cadence.png) | [PDF](../../results/workflow/office-d-3000-001/plots/01_training_by_cadence.pdf) |
| 1000、2000、3000 回合的整体与切换正确率 | [PNG](../../results/workflow/office-d-3000-001/plots/02_accuracy_by_budget.png) | [PDF](../../results/workflow/office-d-3000-001/plots/02_accuracy_by_budget.pdf) |
| 各种子正确派发的类别数 | [PNG](../../results/workflow/office-d-3000-001/plots/03_five_class_learning.png) | [PDF](../../results/workflow/office-d-3000-001/plots/03_five_class_learning.pdf) |

[配置](../../results/workflow/office-d-3000-001/formal/metadata.json) · [逐种子原始评分](../../results/workflow/office-d-3000-001/formal/milestone_scores.csv) · [统计与后期回退](../../results/workflow/office-d-3000-001/formal/summary.json) · [权重和逐步日志](../../results/workflow/office-d-3000-001/formal/fits) · [边界测试](../../results/workflow/office-d-3000-001/boundary-tests.log) · [重载复算](../../results/workflow/office-d-3000-001/formal-verification.json)

CPPO 权重可由 `scripts.chapter4.baseline.load_frozen(path, pair)` 直接读取。`pair=0,1,2` 对应轨迹种子 1701、1702、1703。

```sh
run_dir=results/workflow/office-d-3000-001/formal
.venv/bin/python -B -m unittest discover -s tests -p 'test_office_scheme_d_3000ep.py'
.venv/bin/python -B -m scripts.office_scheme_d_3000ep verify "$run_dir"

replay_root=$(mktemp -d /tmp/office-d-3000.XXXXXXXX)
.venv/bin/python -B -m scripts.office_scheme_d_3000ep run --stage formal "$replay_root/formal"
.venv/bin/python -B -m scripts.office_scheme_d_3000ep verify "$replay_root/formal"
.venv/bin/python -B -m scripts.plot_office_scheme_d_3000ep "$replay_root/formal" "$replay_root/plots"
```

本报告结论限于方案 D 的合成工单仿真。
