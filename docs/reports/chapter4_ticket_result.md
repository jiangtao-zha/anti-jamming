# 第四章工单实验执行记录

三组完整观测 CPPO 的 9,600 步逐步实得奖励均复现历史记录。缺测补偿通过小测和约束检查。正式工单对照显示，窗口 4 的 Mask-GRU 相对零填充的特征 MSE 下降 46.4%，全步正确派单率的配对差异为 −3.56 ± 4.80 个百分点。[完整实验报告](../chapter4/report.md)

| 文件 | 改动 |
| --- | --- |
| `scripts/chapter4/baseline.py` | 按原工单设置复跑 CNN-PPO，保存并重新加载冻结权重 |
| `scripts/chapter4/missing.py` | 按配额采样缺测段，构造因果历史窗口、LOCF 和单向 GRU |
| `scripts/chapter4/run.py` | 执行训练、缺测率与窗口实验、输入消融、配对留出评价和单步计时 |
| `scripts/chapter4/verify.py` 与 `tests/test_chapter4_ticket_observations.py` | 检查掩码、分区、权重和逐步数据，覆盖回合边界与信息泄漏 |
| `scripts/chapter4/plot.py` | 将正式数据绘制成 8 张图，每张提供 PNG 和 PDF |
| `results/chapter4/smoke/` 与 `results/chapter4/formal/` | 配置、权重、训练日志、掩码、逐步数据、统计和图 |

独立分支为 `task/chapter4-ticket-observations`，基于 `99ffa18`。基线核验提交 `5f2bca4`，实验实现提交 `5d1bfbc`，小规模验证提交 `6bf094c`。正式运行配置记录了启动实验时的提交，汇总提交及差异以交付目录的 Git 记录为准。

| 检查命令 | 结果 |
| --- | --- |
| `.venv/bin/python -B -m unittest discover -s tests -v` | 18 项通过 |
| `.venv/bin/python -B -m scripts.chapter4.verify --run-dir results/chapter4/smoke` | 3,360 条记录，30,240 个动作 |
| `.venv/bin/python -B -m scripts.chapter4.verify --run-dir results/chapter4/formal` | 161,280 条记录，1,451,520 个动作 |

当前结论限于类别已知的固定原型工单。即使特征均方误差降低，动作选中率仍可能下降。工单日志没有雷达探测、目标跟踪或测距数据。雷达动态基线的策略权重核验仍有缺口，记录在基线审查中。[基线材料](../chapter4/baseline_audit.md) · [测试与复现实验命令](../chapter4/report.md#6-证据与复现)
