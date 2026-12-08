# 第三章补充验证 · 方案 D 的 1000 与 2000 回合

CPPO 的整体正确率从 **78.77% 升到 85.75%**，配对平均提升 **6.98 个百分点**，提升全部来自种子 43。2000 回合末点只有 **1/3** 的 CPPO 权重能把五类工单全部派往正确部门。跨种子的整体正确率标准差从 0.49 增至 12.34 个百分点。

## 配置与配对核验

沿用方案 D 的状态转移、每回合 16 步、每 8 步更新，以及 `(42,1701)`、`(43,1702)`、`(44,1703)` 三组配对种子。CPPO 和 Standard PPO 各从对应初始化训练 2000 回合。每次拟合有 32,000 步、4,000 次 PPO 更新和 12,000 次 Adam 更新，其他训练参数直接核对 1000 回合的归档。

轨迹生成器先重放原 1000 回合的生成过程，再用相同随机流生成后 1000 回合。动作抽样也从原随机流起点连续取样，第 1000 回合后继续使用当前优化器与 PyTorch 随机流。六次拟合的前 1000 回合轨迹、逐步动作和奖励、更新记录、末点策略表及权重指纹均与归档一致。使用同一个 191 回合留出集，3,056 步中包含 773 个切换步。按末点策略的最大概率动作评分。

## 结果

下表为三组种子的均值 ± 样本标准差，`pp` 表示百分点。固定规则在两个预算下的结果相同。

| 方法 | 训练回合 | 整体正确率 | 持续步正确率 | 切换步正确率 |
| --- | ---: | ---: | ---: | ---: |
| CPPO | 1000 | 78.77% ± 0.49 pp | 78.62% ± 0.52 pp | 78.70% ± 0.37 pp |
| CPPO | 2000 | 85.75% ± 12.34 pp | 85.64% ± 12.44 pp | 85.73% ± 12.37 pp |
| Standard PPO | 1000 | 60.68% ± 21.60 pp | 60.77% ± 21.75 pp | 61.02% ± 20.64 pp |
| Standard PPO | 2000 | 73.45% ± 13.17 pp | 73.44% ± 13.22 pp | 73.91% ± 13.15 pp |
| 当前类别固定规则 | — | 100.00% | 100.00% | 100.00% |
| 上一类别固定规则 | — | 74.71% | 100.00% | 0.00% |

| 初始化 / 轨迹种子 | CPPO 整体 1000 → 2000 | Standard PPO 整体 1000 → 2000 | CPPO 第 2000 回合类别核验 |
| --- | ---: | ---: | --- |
| 42 / 1701 | 79.06% → 79.06% | 60.24% → 81.05% | 4/5，休假类错分 |
| 43 / 1702 | 79.06% → 100.00% | 39.30% → 58.25% | 5/5 |
| 44 / 1703 | 78.21% → 78.21% | 82.49% → 81.05% | 4/5，报销类错分 |

- **训练趋势。** CPPO 在两个预算各自最后 100 回合的平均每步奖励从 0.783 升到 0.878，Standard PPO 从 0.601 升到 0.779。CPPO 在第 1801–1900 回合的均值为 0.846，末段仍在变化。
- **种子稳定性。** CPPO 的整体配对提升为 **6.98 ± 12.09 个百分点**，切换步提升为 **7.03 ± 12.17 个百分点**。Standard PPO 的整体配对提升为 **12.77 ± 12.34 个百分点**，两个种子提高、一个略降。2000 回合时 CPPO 平均领先 12.30 个百分点，在三组中只有种子 43 领先。
- **五类学习。** CPPO 种子 44 在第 1500 回合曾正确派发五类，第 2000 回合再次错分报销类。种子 43 在预定检查点中直到第 2000 回合才正确派发五类。Standard PPO 末点三组均有类别错分。从第 1000 回合起每 250 回合读取一次策略表，固定使用第 2000 回合权重作为最终结果。延长训练提高了平均奖励与准确率，稳定掌握五类仍待验证。

## 交付与复现

六次重训耗时 79.36 秒，保存了全部权重、训练轨迹、逐步奖励和策略更新日志。CPPO 的三个 2000 回合权重均通过第四章加载器重载，参数 `pair` 的顺序 0、1、2 对应 [1701](../../results/workflow/office-d-2000-001/formal/fits/cppo--1701/complete_cppo.pt)、[1702](../../results/workflow/office-d-2000-001/formal/fits/cppo--1702/complete_cppo.pt)、[1703](../../results/workflow/office-d-2000-001/formal/fits/cppo--1703/complete_cppo.pt)。

| 图表 | PNG | PDF |
| --- | --- | --- |
| 训练奖励曲线 | [PNG](../../results/workflow/office-d-2000-001/plots/01_reward_curves.png) | [PDF](../../results/workflow/office-d-2000-001/plots/01_reward_curves.pdf) |
| 整体和切换步的逐种子对比 | [PNG](../../results/workflow/office-d-2000-001/plots/02_paired_accuracy.png) | [PDF](../../results/workflow/office-d-2000-001/plots/02_paired_accuracy.pdf) |
| 五类工单决策核验 | [PNG](../../results/workflow/office-d-2000-001/plots/03_five_category_audit.png) | [PDF](../../results/workflow/office-d-2000-001/plots/03_five_category_audit.pdf) |

[实验配置](../../results/workflow/office-d-2000-001/formal/metadata.json) · [固定测试轨迹](../../results/workflow/office-d-2000-001/formal/tracks/scheme-d--holdout-90619.npz) · [训练日志](../../results/workflow/office-d-2000-001/formal/run.log) · [配对统计及类别轨迹](../../results/workflow/office-d-2000-001/formal/comparison.json) · [前缀一致性与重载证据](../../results/workflow/office-d-2000-001/formal-verification.json)

```sh
archive=results/workflow/office-d-2000-001/formal
.venv/bin/python -B -m scripts.office_scheme_d_2000ep verify "$archive"

replay_root=$(mktemp -d /tmp/office-d-2000.XXXXXXXX)
.venv/bin/python -B -m scripts.office_scheme_d_2000ep run --stage formal "$replay_root/formal"
.venv/bin/python -B -m scripts.office_scheme_d_2000ep verify "$replay_root/formal"
.venv/bin/python -B -m scripts.plot_office_scheme_d_2000ep "$replay_root/formal" "$replay_root/plots"
```

结论限定于方案 D 的合成工单仿真。
