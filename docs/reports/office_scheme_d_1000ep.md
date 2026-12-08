# 第三章 · 方案 D 完整观测工单验证

方案 D 的 CPPO 在三组种子上取得 **78.77% ± 0.49 个百分点**的留出正确率，平均高于 Standard PPO。三组 CPPO 各有四类工单被派到正确部门。在同一批 D 测试轨迹上，原方案 C 的 CPPO 达到 **93.68% ± 10.94 个百分点**，方案 D 重训的均值低 **14.91 个百分点**。本次结果限定于合成工单。

## 配置

- 方案 D 直接复用第四章封存的 15 状态矩阵。类别持续 1、2 步时切换概率为 5%，持续至少 3 步时为 65.241%。发生切换后以 90% 的概率移向循环下一类。回合初始类别均匀，持续年龄为 1。
- CPPO 和 Standard PPO 各训练三组种子 `(42,1701)`、`(43,1702)`、`(44,1703)`。每次 1000 回合 × 16 步，共 16,000 步、每 8 步更新、2,000 次 PPO 更新和 6,000 次 Adam 更新。训练参数、输入、奖励及第 8 步的同回合续值均与 C 的正式配置一致。两种算法在同种子对共享训练轨迹和动作抽样随机数。
- 完整观测指可用的当前工单输入。CPPO 读取当前类别和 CNN 原型，Standard PPO 读取当前类别编码。持续年龄用于仿真状态转移。评价使用末端权重的最大概率动作。
- 主评测直接复用第四章 D 的独立随机流所生成的 191 条固定留出轨迹，共 3,056 步，其中首步 191、持续步 2,092、切换步 773。C 归档保留原 3,072 步评分，并用其封存的策略概率在 D 的同一批轨迹上重新评分。

## 训练与测试

学习策略为三个配对种子的均值 ± 样本标准差，`pp` 表示百分点。固定规则只汇总一次。

| 方法 · D 训练及 D 测试 | 训练每步奖励率 | 整体正确率 | 持续步正确率 | 切换步正确率 |
| --- | ---: | ---: | ---: | ---: |
| CPPO | 65.31% ± 6.62 pp | 78.77% ± 0.49 pp | 78.62% ± 0.52 pp | 78.70% ± 0.37 pp |
| Standard PPO | 47.49% ± 11.58 pp | 60.68% ± 21.60 pp | 60.77% ± 21.75 pp | 61.02% ± 20.64 pp |
| 当前类别固定规则 | — | 100.00% | 100.00% | 100.00% |
| 上一类别固定规则 | — | 74.71% | 100.00% | 0.00% |

| 初始化 / 轨迹种子 | CPPO 整体 / 切换 | Standard PPO 整体 / 切换 |
| --- | ---: | ---: |
| 42 / 1701 | 79.06% / 78.91% | 60.24% / 61.32% |
| 43 / 1702 | 79.06% / 78.91% | 39.30% / 40.23% |
| 44 / 1703 | 78.21% / 78.27% | 82.49% / 81.50% |

D 的 CPPO 每步训练奖励从前 100 回合的 0.484 升至第 801–900 回合的 0.694，再升至末 100 回合的 0.783。Standard PPO 相应为 0.261、0.552、0.601。CPPO 末段仍在上升和波动，1000 回合不足以确认充分收敛。留出整体的配对领先为 **18.10 ± 22.03 个百分点**，三组中有两组领先。

| 训练环境 → 测试环境 | CPPO 整体 / 切换 | Standard PPO 整体 / 切换 |
| --- | ---: | ---: |
| C → C · 已归档 | 93.34% / 93.32% | 79.20% / 79.47% |
| C → D · 同一 D 测试集 | 93.68% / 93.83% | 78.82% / 79.00% |
| D → D · 本次训练 | 78.77% / 78.70% | 60.68% / 61.02% |

D 的 CPPO 在持续步和切换步上的平均正确率只差 0.08 个百分点。种子 42 和 43 错分休假类，种子 44 错分报销类。这两类的错分都跨越持续和切换情形。三组 CPPO 的分数接近，说明错误规模接近，具体未学会的类别仍可能随种子变化。C 和 D 的训练类频都接近均匀，3,000 条训练轨迹中不同的类别序列分别有 2,993 条与 1,897 条。该对照同时改变持续时间和转移方向，现有结果无法分离二者各自对训练的影响。

固定 D 留出集中有 109 条轨迹的类别序列与某条 D 训练序列相同，这是独立抽样下周期路径的自然重复。保留整批轨迹用于主评测，以维持既定测试分布。在其余 82 条轨迹上重新计算，D 训练 CPPO 的平均正确率为 77.24%，C 训练 CPPO 为 94.13%。

## 第四章复用和验证

三组 D CPPO 权重均已用第四章的 `scripts.chapter4.baseline.load_frozen(path, pair)` 重载，`pair=0,1,2` 对应 [1701](../../results/workflow/office-d-1000-001/formal/fits/cppo--1701/complete_cppo.pt)、[1702](../../results/workflow/office-d-1000-001/formal/fits/cppo--1702/complete_cppo.pt)、[1703](../../results/workflow/office-d-1000-001/formal/fits/cppo--1703/complete_cppo.pt)。复用 [D 配置](../../results/workflow/office-d-1000-001/formal/metadata.json) 和 [固定留出轨迹](../../results/workflow/office-d-1000-001/formal/tracks/scheme-d--holdout-90619.npz) 可复现三组完整观测参照。后续使用这些权重评测缺测补偿时，应逐种子对照各自完整观测结果，以量化缺测带来的变化。先前第四章 D/E 实验使用的是 C 权重。

正式运行耗时 39.62 秒，六次拟合的日志、逐步奖励、更新记录、权重和数据均已封存。[运行日志](../../results/workflow/office-d-1000-001/formal/run.log) · [正式统计](../../results/workflow/office-d-1000-001/formal/summary.json) · [C/D 配对比较](../../results/workflow/office-d-1000-001/formal/comparison.json) · [小测验证](../../results/workflow/office-d-1000-001/smoke-verification.json) · [重载复算](../../results/workflow/office-d-1000-001/formal-verification.json)

| 图 | PNG | PDF |
| --- | --- | --- |
| C/D 训练曲线 | [PNG](../../results/workflow/office-d-1000-001/plots/01_training_reward.png) | [PDF](../../results/workflow/office-d-1000-001/plots/01_training_reward.pdf) |
| D 算法性能 | [PNG](../../results/workflow/office-d-1000-001/plots/02_algorithm_metrics.png) | [PDF](../../results/workflow/office-d-1000-001/plots/02_algorithm_metrics.pdf) |
| 三组种子 | [PNG](../../results/workflow/office-d-1000-001/plots/03_seed_stability.png) | [PDF](../../results/workflow/office-d-1000-001/plots/03_seed_stability.pdf) |
| C/D 留出对比 | [PNG](../../results/workflow/office-d-1000-001/plots/04_scheme_c_d_comparison.png) | [PDF](../../results/workflow/office-d-1000-001/plots/04_scheme_c_d_comparison.pdf) |

```sh
run_dir=results/workflow/office-d-1000-001/formal
.venv/bin/python -B -m scripts.office_scheme_d_1000ep verify "$run_dir"

replay_root=$(mktemp -d /tmp/office-scheme-d.XXXXXXXX)
.venv/bin/python -B -m scripts.office_scheme_d_1000ep run --stage formal "$replay_root/formal"
.venv/bin/python -B -m scripts.office_scheme_d_1000ep verify "$replay_root/formal"
.venv/bin/python -B -m scripts.plot_office_scheme_d_1000ep "$replay_root/formal" "$replay_root/plots"
```
