# 第四章观测机制与训练目标验证结果

固定 1000 回合、每 8 步更新的三组工单基线。隐藏类别让零填充的缺测步正确率下降 48.66 个百分点，使用特征历史的两种补偿更能抵抗该损失。任务感知 GRU 的缺测步正确率比普通 GRU 在两组均高约 0.63 个百分点，验证分类损失下降、留出特征 MSE 增加。部分缺测下零填充的平均正确率最高，完整缺测下上一有效帧填充最高。[完整报告](../chapter4/observation_objective.md)

| 文件 | 实现与证据 |
| --- | --- |
| `scripts/chapter4/baseline.py` 和 `scripts/chapter4/run.py` | 缺测类别采用零类别向量，验证并记录可选分类目标。原补充实验仍使用默认接口 |
| `scripts/chapter4/observation_objective.py` | 冻结三组 CPPO，沿用三个数据分区与普通 GRU 权重，对两种观测条件分别训练任务感知 GRU |
| `tests/test_chapter4_observation_objective.py` 和 `scripts/chapter4/verify_observation_objective.py` | 检查类别遮蔽、梯度隔离、归档文件指纹、权重、验证停止及逐步对照 |
| `scripts/chapter4/plot_observation_objective.py` | 按保存的统计和损失数据绘制五张图 |
| `results/chapter4/observation_objective/` | 小测、正式权重、损失日志、随机种子、数据指纹、逐步记录、统计和 PNG/PDF |

| 验证 | 结果 |
| --- | --- |
| `.venv/bin/python -B -m unittest discover -s tests -v` | 23 项通过 |
| 小测和保存产物复验 | 2 个端点、107,520 条时间记录、537,600 个方法决策 |
| 正式训练和保存产物复验 | 6 个端点、322,560 条时间记录、1,612,800 个方法决策 |
| 原有结果的回归检查 | 固定工单测试下四个部分缺测对照分数与归档结果相符。0% 缺测和正常步的动作概率逐元素一致 |

第三章动态雷达对照的训练入口和可加载的完整观测策略权重在当前参考分支均缺少。结果适用于类别由固定合成原型表示的工单环境。缺测类别的零向量也引入了冻结策略输入的分布变化。[复现命令](../chapter4/observation_objective.md#4-图表与复现)

独立分支为 `task/chapter4-observation-objective`，基于 `b17fa9c`。实验实现提交为 `9c6fe61`，结果的最终提交和差异随本地 Git 记录保存。
