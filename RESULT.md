# 第四章 GRU 时序补偿验证

任务 `CH4-GRU-001`，运行 `gru-adaptation-001`。三个种子完成正式实验。残差 GRU 相比普通 GRU 略微提高了派单正确率，两种缺测条件均未达到预设的稳定领先标准。第三章动态雷达基线仍处于 **BLOCKED**。[进度看板](STATUS.md)

## 1. 任务目标

核验第三章动态完整观测基线的复现条件。在独立工单仿真中，检验改变 GRU 的特征表达能否减少派单性能损失，并判断重建误差与正确率分离的原因。

## 2. 物理模型与假设

工单环境有五个类别和五个服务部门。类别每步以 0.70 的概率保持，转到每个其他类别的概率为 0.075。各类别有固定的合成信号原型，冻结 CNN 产生彼此可区分的特征。正确派单奖励为 1。

在这个对称的一阶马尔可夫模型中，距最后一次看见类别 $d$ 步时，该类别仍为当前类别的概率是 $0.2+0.8(5/8)^d$。相隔 1、2、4、8 步时分别为 70.0%、51.3%、32.2%、21.9%。给定最近可见类别，更早的类别在生成模型中不提供额外的当前类别信息。部分缺测保留当前类别，类别本身可决定正确部门。

MSE 最小的特征预测是各类别原型的后验加权均值。派单选取冻结 Actor 评分最高的部门，取决于预测特征落入哪个决策区域。逐步检查特征误差、正确部门相对最佳错误部门的概率差及派单结果。

## 3. 最终执行方案

保留完整观测、零填充、回合内上一有效帧（LOCF）、普通 GRU 和已有任务感知 GRU。新增残差 GRU，取最近 4 步内最后一个有效特征作为起点，GRU 学习需要加上的修正量。窗内无有效帧时填零。普通与残差 GRU 的纯 MSE 目标、窗口、宽度、冻结策略和试验划分相同。已有任务感知 GRU 提供原结构下的重建加分类损失对照。

部分缺测隐藏信号而保留当前类别，完整缺测同时遮蔽两者。两种条件共享残差权重，已有任务感知模型沿用各条件的归档权重。解析诊断另外将后验均值和最可能类别原型送入同一冻结 Actor。[批准方案](PLAN.md)

## 4. 仿真参数与运行环境

使用种子 41017、41959、42863，复用 1000 回合、每 8 步更新的冻结工单 CPPO。每种子的训练、验证和测试集包含 100、80、160 个 16 步回合。输入窗口 4，隐藏宽度 32，Adam 学习率 0.002，批量 256，最多 48 轮。检查点取验证 MSE 最低的最早一轮。实际使用 arm64 CPU、单线程、Python 3.12.13 与 PyTorch 2.12.0。

评测包含 0% 参考，以及 10%／20%／30%／50% 下的随机缺测和连续 1／2／4／8 步缺测。主指标在每种子内等权平均 20 个非零场景，再跨种子计算样本标准差。配对差在同一种子、条件和掩码上计算。0% 条件单列，缺测步指标无分母。

| 种子 | 训练轮数 | 选中轮次 | 选中验证 MSE |
| --- | ---: | ---: | ---: |
| 41017 | 26 | 18 | 2.5625 |
| 41959 | 20 | 16 | 3.4105 |
| 42863 | 24 | 16 | 2.9488 |

三个种子均触发验证早停。实际共 70 轮、2,450 次优化器更新。训练及评分命令耗时 12.02 秒，峰值内存约 771 MB。正式评价包含 322,560 个时间行、1,935,360 个主要方法决策，两种条件各包含 42,240 个缺测步。[运行配置](results/workflow/gru-adaptation-001/formal/config.json) · [训练曲线数据](results/workflow/gru-adaptation-001/formal/epochs.csv) · [耗时](results/workflow/gru-adaptation-001/formal/runtime.json)

## 5. 仿真结果

表内缺测正确率为三种子均值 ± 样本标准差。MSE 在缺测步的 256 维特征上计算，按部分／完整缺测报告。

| 方法 | 部分缺测整体正确率 | 部分缺测步正确率 | 完整缺测整体正确率 | 完整缺测步正确率 | 特征 MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整观测 | 100.00% | 100.00 ± 0.00% | 100.00% | 100.00 ± 0.00% | 0／0 |
| 零填充 | 91.09% | 67.99 ± 10.76% | 77.77% | 19.33 ± 2.33% | 5.7430／5.7430 |
| 上一有效帧 | 87.89% | 56.34 ± 1.34% | 86.51% | 51.53 ± 0.44% | 3.6483／3.6483 |
| 普通 GRU | 88.86% | 59.94 ± 2.08% | 86.15% | 50.35 ± 0.80% | 2.9293／2.9293 |
| 任务感知 GRU | 89.06% | 60.57 ± 2.20% | 86.36% | 50.99 ± 0.50% | 3.1991／3.1918 |
| 残差 GRU | 89.00% | 60.38 ± 2.44% | 86.31% | 50.82 ± 0.61% | 2.9296／2.9296 |

| 残差 GRU 相比 | 部分缺测步差值（百分点） | 完整缺测步差值（百分点） |
| --- | ---: | ---: |
| 零填充 | −7.61 ± 8.41，0／3 种子提高 | +31.49 ± 2.81，3／3 |
| 上一有效帧 | +4.04 ± 1.13，3／3 | −0.71 ± 0.44，0／3 |
| 普通 GRU | +0.45 ± 0.38，3／3 | +0.47 ± 0.20，3／3 |
| 任务感知 GRU | −0.19 ± 0.31，1／3 | −0.17 ± 0.17，1／3 |

残差结构相对普通 GRU 的整体正确率提高 0.14 和 0.16 个百分点，缺测 MSE 微升约 0.0004。两个观测条件都未达到每个种子均胜过四个补偿对照的验收判据。已有任务感知目标比普通 GRU 提高约 0.63 个百分点的缺测正确率，同时增加特征 MSE。[均值和标准差](results/workflow/gru-adaptation-001/formal/summary.csv) · [配对差](results/workflow/gru-adaptation-001/formal/paired_summary.csv) · [判据结果](results/workflow/gru-adaptation-001/formal/stability.json)

**观测和状态切换。** 部分缺测时，10%／20%／30%／50% 场景的残差缺测正确率依次为 61.75%、60.33%、59.90%、59.57%，零填充四档均领先。完整缺测时对应 52.40%、50.95%、50.86%、49.08%，上一有效帧四档均领先。完整缺测的连续段长度为 1、2、4、8 步时，残差正确率分别为 65.39%、56.94%、41.89%、31.24%。4 步及 8 步时分别高于普通 GRU 1.41 和 0.76 个百分点，仍低于上一有效帧的 42.80% 和 33.75%。按缺测时间行汇总，相比普通 GRU，残差在类别保持步提高约 0.90 和 1.00 个百分点，在类别切换步下降约 0.34 和 0.32 个百分点。完整缺测时，最近有效帧距当前 1 步、4 步和超过 4 步的残差正确率分别为 69.16%、27.36% 和 19.12%。[各场景汇总](results/workflow/gru-adaptation-001/formal/scenario_summary.csv) · [分层计数](results/workflow/gru-adaptation-001/formal/group_metrics.csv)

**误差与决策。** 完整缺测下，解析后验均值的特征 MSE 为 2.3947，低于上一有效帧的 3.6483，缺测正确率为 50.72%，低于后者的 51.53%。普通 GRU 相比上一有效帧，在 16,860 个完整缺测步降低了 MSE，其中 921 个由错转对、15,939 个正确性不变。综合全部缺测步，965 个由错转对，1,516 个由对转错。旧归档的 42,240 个完整缺测步上，上一有效帧与整回合最近类别的理论 MAP 派单逐条一致。按实际缺测年龄计算的生成模型期望为 52.44%，只看 4 步历史时为 52.04%。这解释了旧信息、类别切换和重建目标三者为什么会约束正确率。[误差与正确性转移](results/workflow/gru-adaptation-001/formal/error_decision_counts.csv) · [MAP 独立核对](results/workflow/gru-adaptation-001/baseline_map_review.json)

**计算开销。** 普通和残差 GRU 都有 36,480 个额外参数。单线程 CPU 从就绪历史到 Actor 选动作的单次中位延迟，残差约 87.1–87.6 微秒，普通 GRU 约 74.9–75.2 微秒，上一有效帧约 25.7–26.1 微秒。每个种子、观测条件、方法和查询类型预热 64 次，测量 320 次。[原始延迟](results/workflow/gru-adaptation-001/formal/latency_raw.csv) · [延迟汇总](results/workflow/gru-adaptation-001/formal/latency_summary.csv)

综合结果和训练曲线 [PNG](results/workflow/gru-adaptation-001/formal/figures/office_gru_adaptation_overview.png) · [PDF](results/workflow/gru-adaptation-001/formal/figures/office_gru_adaptation_overview.pdf)。随机及连续缺测下的误差与正确率诊断 [PNG](results/workflow/gru-adaptation-001/formal/figures/office_gru_adaptation_error_diagnostics.png) · [PDF](results/workflow/gru-adaptation-001/formal/figures/office_gru_adaptation_error_diagnostics.pdf)。

## 6. 独立验证与验收证据

方案与烟测均通过独立复查。小测重放 107,520 个时间行与 645,120 次主方法决策，完整保留修正前后的验证日志。正式执行方校验重放两种观测条件，630 行旧对照指标原值重现；冻结权重指纹一致，0% 条件和全部可见时刻的特征及派单概率逐元素一致。Critic 独立重放 42,240 个候选补偿特征、322,560 个候选概率向量和 1,612,800 次历史对照派单，复算按场景、切换和历史年龄的分层与配对统计。三个正式原始数据和权重对、正式图件与日志清单指纹均通过核验。[基线复核](results/workflow/gru-adaptation-001/baseline_review.json) · [方案复验](results/workflow/gru-adaptation-001/plan_review_v2.json) · [烟测复验](results/workflow/gru-adaptation-001/smoke_review.json) · [正式数据清单](results/workflow/gru-adaptation-001/formal/manifest.json) · [正式独立验收](results/workflow/gru-adaptation-001/formal_review.json) · [图件及日志清单](results/workflow/gru-adaptation-001/formal/logs/evidence_manifest.json)

## 7. 错误及修正记录

- `F-CH4-PLAN-001`。原方案将窗外不变性断言用到了禁用的原始间隔通道。Planner 限定模型实际读取的通道和预测，独立定义 LOCF 的全回合历史，并明确各级缺测分母。Critic 重放原反例后关闭反馈。
- `F-CH4-SMOKE-002`。Float32 累加使四条概率向量超出验证器阈值。保留原始数据和 $2\times10^{-7}$ 阈值，用 Float64 重新求和。860,160 条原向量全部通过，受控超差仍被检出。Critic 独立复验后关闭反馈。[反馈台账](FEEDBACK.json) · [经验记录](LESSONS.md)

阶段提交包括基线核验 `df25bbb`、批准方案 `5a982f5`、初始烟测 `1ee351a`、烟测复验和正式训练代码 `adefda0`、正式原始产物 `7d4827e`。Mac 工作区在正式评分和首次绘图后短暂断连；恢复后核验原始产物并继续验收，正式训练执行一次。

## 8. 不确定性与局限性

第三章动态雷达对照为 **BLOCKED**。公开输入提交保留 200 步回放汇总和日志；本地历史 `cb1f970` 有动态入口候选，仍缺与其匹配的完整观测策略权重、配置及留出评测清单。动态状态转移、观测接口、动作空间、奖励和评价标准的一致性尚未通过复现。工单使用合成特征和派单奖励，雷达检测与测距评价留在各自环境中。[基线复现材料核验](results/workflow/gru-adaptation-001/baseline_audit.json)

三组种子用于描述可复现性。相同轨迹跨场景重复，细分样本和对照之间具有依赖。理论参考受对称马尔可夫链和固定原型假设约束。证据支持观测时效限制和重建／派单目标偏差，残差改动取得局部小幅收益，尚缺超过最强简单补偿的稳定证据。

## 9. 复现方法

从任务分支检出目录执行以下命令。复跑写入临时目录，归档数据、训练日志、逐步 NPZ、模型权重和综合图均位于本次正式运行目录。

```sh
.venv/bin/python -B -m unittest discover -s tests -p 'test_chapter4*.py' -v
replay_dir=$(mktemp -d)
.venv/bin/python -B -m scripts.chapter4.gru_adaptation --profile smoke --output-dir "$replay_dir/smoke"
.venv/bin/python -B -m scripts.chapter4.verify_gru_adaptation --run-dir "$replay_dir/smoke"
.venv/bin/python -B -m scripts.chapter4.gru_adaptation --profile formal --output-dir "$replay_dir/formal"
.venv/bin/python -B -m scripts.chapter4.verify_gru_adaptation --run-dir "$replay_dir/formal"
.venv/bin/python -B -m scripts.chapter4.plot_gru_adaptation --run-dir "$replay_dir/formal" --output-dir "$replay_dir/formal/figures"
.venv/bin/python -B -m scripts.agent_workflow check --final
```

[正式运行目录](results/workflow/gru-adaptation-001/formal) · [代码入口](scripts/chapter4/gru_adaptation.py) · [独立校验入口](scripts/chapter4/verify_gru_adaptation.py) · [绘图源代码](scripts/chapter4/plot_gru_adaptation.py)

## 10. 最终状态

PASS
