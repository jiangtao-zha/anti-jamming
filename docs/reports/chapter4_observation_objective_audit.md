# 第四章观测机制与训练目标核查

核查日期为 2026-12-07。已核验 GitHub 上的原始工单观测试验提交 `e3fa1a4ae87248763575775311201b73855a2384`，以及 PPO 补充实验提交 `81547fe3591eeeb2196d1b6d9200db3ccdb484d1`。本次核查覆盖项目工作区、对应的本地 Git 快照和 GitHub 分支。检查使用已归档文件、哈希及历史日志。

## 已完成并保存

PPO 补充实验覆盖 500 与 1000 回合、8/16/32 步更新间隔和三个配对种子，共 18 个训练端点。五种方法使用原第四章工单试验的轨迹和掩码。三个分区文件的哈希与补充实验配置记录一致。

| 交付物 | 核查结果 | 证据 |
| --- | --- | --- |
| 代码 | 补充实验入口、原 PPO 训练过程、五种方法的评测、绘图与复验脚本均已保存。历史日志记录 20 项单元测试通过 | [实验入口](../../scripts/chapter4/supplement.py) · [复验脚本](../../scripts/chapter4/verify_supplement.py) · [绘图脚本](../../scripts/chapter4/plot_supplement.py) · [测试日志](../../results/chapter4/supplement/smoke/unit.log) |
| 训练结果 | 18 个端点各有一份 CPPO 和两份 GRU 权重，共 54 份。各端点的 PPO 更新与 GRU 验证损失日志齐全 | [配置](../../results/chapter4/supplement/formal/config.json) · [逐 epoch 日志](../../results/chapter4/supplement/formal/gru_training.csv) · [配置汇总](../../results/chapter4/supplement/formal/configuration_summary.csv) |
| 实验图 | 五张图均有 PNG 和 PDF，逐张检查了文件格式 | [图集](../chapter4/ppo_supplement_figures.md) |
| 原始数据 | 18 份逐步 PPO 记录及 18 份压缩逐步测试表齐全。测试表共 967,680 条时间记录，历史复验记录对应 4,838,400 个方法决策 | [逐条件结果](../../results/chapter4/supplement/formal/metrics_by_seed.csv) · [历史复验日志](../../results/chapter4/supplement/formal/verify.log) |
| 实验报告 | 完整报告与执行记录均可打开。报告及图集的相对链接通过检查 | [完整报告](../chapter4/ppo_supplement.md) · [执行记录](chapter4_ppo_supplement_result.md) |

补充实验的 262 个变更文件与本地归档和 Git 工作树的 SHA-256 均一致。原工单快照的 95 个交付文件中，92 个内容仍一致，另 3 个 Python 模块的差异来自已提交的补充实验实现。

## 两项改进的交付状态

| 项目 | 当前代码和证据 | 状态 |
| --- | --- | --- |
| 观测机制改进 | 已有缺测掩码、LOCF、GRU 和 Mask-GRU。补充实验复用同一批掩码，策略输入仍包含当前工单类别的 one-hot 编码 | 当前分支未找到独立的观测机制改动及对应实验产物。[掩码代码](../../scripts/chapter4/missing.py) · [策略输入](../../scripts/chapter4/baseline.py#L53) |
| 训练目标改进 | 补充实验改变了 PPO 回合数和更新间隔，并用验证集误差决定 GRU 的停止时机。GRU 的训练损失仍是特征预测均方误差 | 当前分支未找到训练目标变更及其对照数据。[GRU 损失实现](../../scripts/chapter4/run.py#L106) |

## 阻塞

在当前工作区、保存的 Git 快照及 GitHub 分支中，缺少能定位这两项新改进的提交、实验目录或报告，因此无法确认该轮改进任务是否在其他工作区完成。原存档的结论适用于类别已知的工单环境，其中的图表与数据对应 PPO 训练配置对照。

本核查记录基于 `task/chapter4-ppo-supplement` 的实验提交 `81547fe`，供后续核对新产物时使用。
