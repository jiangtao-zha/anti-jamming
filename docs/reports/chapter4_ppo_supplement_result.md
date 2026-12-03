# 第四章 PPO 回合数与更新间隔补充验证

已在原工单分支 `e3fa1a4` 上完成 6 个配置、每个 3 个配对种子的实验。每 8 步更新的完整观测正确率在两个训练预算下均为 100%。1000 回合时 Mask-GRU 比原实验提高 1.78 个百分点，在同组低于零填充 2.27 个百分点。各组的两种 GRU 都将相对零填充的重建误差降至约一半。[完整实验报告](../chapter4/ppo_supplement.md)

| 位置 | 本次改动 |
| --- | --- |
| `scripts/chapter4/baseline.py` | 复用原 CPPO、样本和优势估计过程，在匹配的训练前缀保存两个固定回合数的权重 |
| `scripts/chapter4/run.py` 和 `scripts/chapter4/verify.py` | 向现有 GRU 训练入口加入可选的验证平台停止规则，并支持原评测和验证仅运行指定补偿方法 |
| `scripts/chapter4/supplement.py` | 组织 500/1000 回合和 8/16/32 步配对实验，记录分区哈希、损失、逐步结果及比较表 |
| `scripts/chapter4/verify_supplement.py` 和 `tests/test_chapter4_ppo_supplement.py` | 检查数据隔离、训练前缀复现、PPO 更新计数、权重和逐条结果 |
| `scripts/chapter4/plot_supplement.py` | 保存 5 张统计图的 PNG 与 PDF |
| `results/chapter4/supplement/` | 小测与正式运行的配置、日志、原始数据、权重、分析表及图 |

### 校验

| 验证命令 | 结果 |
| --- | --- |
| `.venv/bin/python -B -m unittest discover -s tests -v` | 20 项通过 |
| `.venv/bin/python -B -m scripts.chapter4.verify_supplement --run-dir results/chapter4/supplement/smoke` | 6 个端点，20,160 条时间记录，100,800 个决策 |
| `.venv/bin/python -B -m scripts.chapter4.verify_supplement --run-dir results/chapter4/supplement/formal` | 18 个端点，967,680 条时间记录，4,838,400 个决策 |

三个更新间隔的 600 回合历史实得奖励都逐步匹配。回合 600 的四项历史留出指标最大差为 0。正式对照复用了原工单的三个补偿数据分区和掩码哈希。具体复现方式及出图命令见实验报告。[复现命令](../chapter4/ppo_supplement.md#4-五张图与复现证据)

正式拟合中有 16 个 GRU 在 48 个 epoch 内未触发平台停止。推断范围为类别已知的合成工单，3 个种子的试验只报告配对描述统计。相对历史 600 / 8 结果同时调整了 PPO 训练预算与 GRU 训练长度。

独立分支 `task/chapter4-ppo-supplement` 的训练实现提交为 `8446364`。后续实验提交及导出差异随本地 Git 记录保存。
