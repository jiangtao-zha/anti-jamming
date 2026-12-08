# 工单方案 C 的 1000 回合完整观测验证

任务 `OFFICE-C-1000`，运行 `office-c-1000-001`。本次训练、评测及模型权重均来自独立办公工单仿真。

## 1. 任务目标

在冻结的方案 C 上比较 CPPO、Standard PPO 和固定派单规则，衡量训练末段表现、整体正确率、切换步正确率及种子间变异，并封存可重载的工单完整观测基线。

## 2. 物理模型与假设

当前类别的连续长度封顶于 3，三档切换概率依次为 1/6、1/4、5/12。切换时在其余四类中均匀抽取。派单动作不影响工单流，正确部门奖励为 1，其余为 0。策略使用当前工单输入，类别年龄和历史用于轨迹生成及分层。

## 3. 最终执行方案

CPPO 和 Standard PPO 在每对种子上共享训练轨迹和动作抽样随机数。每回合第 8 步的非终止截断沿用上一版本的 PPO 续值，第 16 步真实终止的续值为零。日志保留实际 0/1 奖励，留出评测使用固定预算末端权重的贪婪决策。固定规则按当前类别或上一工单类别派单，延迟规则在回合首步使用当前类别。[审定方案](PLAN.md)

## 4. 仿真参数与运行环境

每次拟合 1000 回合，每回合 16 步，每 8 步更新，批量 8、每次 PPO 更新 3 个 epoch、CPU 单线程。三对 `(初始化种子, 训练轨迹种子)` 分别为 `(42,1701)`、`(43,1702)`、`(44,1703)`。六次拟合各执行 16,000 次交互、2,000 次 PPO 更新和 6,000 次 Adam 更新，正式运行共用 48.15 秒，拟合耗时合计 39.85 秒。

所有方法共用按原始字节封存的留出轨迹，种子为 9101、9102、9103，共 3,072 步，其中回合首步 192、类别持续步 2,042、类别切换步 838。环境配置、文件指纹和 Python、NumPy、PyTorch、Matplotlib 版本见 [metadata.json](results/workflow/office-c-1000-001/formal/metadata.json)，耗时见 [timing.json](results/workflow/office-c-1000-001/formal/timing.json)。

## 5. 仿真结果

学习策略汇总为三组拟合种子的均值 ± 样本标准差，`pp` 表示百分点。每组拟合先汇总同一个三轨迹留出集。固定规则是确定性的，汇报一次。

| 方法 | 训练每步奖励率 | 留出整体正确率 | 类别持续步正确率 | 类别切换步正确率 |
| --- | ---: | ---: | ---: | ---: |
| CPPO | 86.30% ± 2.18 pp | 93.34% ± 11.54 pp | 93.39% ± 11.45 pp | 93.32% ± 11.57 pp |
| Standard PPO | 55.56% ± 8.99 pp | 79.20% ± 21.57 pp | 79.09% ± 21.55 pp | 79.47% ± 21.68 pp |
| 当前类别固定规则 | — | 100.00% | 100.00% | 100.00% |
| 延迟一张工单的固定规则 | — | 72.72% | 100.00% | 0.00% |

| 种子对 | 训练奖励率 CPPO / PPO | 整体正确率 CPPO / PPO | 切换步正确率 CPPO / PPO |
| --- | ---: | ---: | ---: |
| 42 / 1701 | 88.11% / 53.75% | 100.00% / 56.93% | 100.00% / 56.80% |
| 43 / 1702 | 86.91% / 47.61% | 100.00% / 100.00% | 100.00% / 100.00% |
| 44 / 1703 | 83.88% / 65.32% | 80.01% / 80.66% | 79.95% / 81.62% |

- **训练收敛。** CPPO 的三种子平均奖励率从前 100 回合的 47.23% 升至末 100 回合的 93.75%。Standard PPO 从 24.73% 升至 70.31%。CPPO 在第 801–900 回合达到 96.71%，种子 44 在末 100 回合下降至 86.50%，仍有训练末段波动。
- **逐种子差异。** CPPO 的平均配对优势为整体 14.14 ± 25.05 个百分点、切换步 13.84 ± 25.44 个百分点。领先集中在种子 42，种子 43 持平，种子 44 的 CPPO 略低。种子 44 的 CPPO 把全部 614 张合同类工单派往财务部门，持续步和切换步均受影响。
- **类别切换。** CPPO 的切换步和持续步均值相差 0.07 个百分点。已知当前类别的规则能够达到满分。当前测试衡量类别刚变时的正确派单能力，结果支持将三组 CPPO 权重作为第四章**工单**基线，缺测损失可逐种子与各自完整观测结果比较。

[训练收敛图](results/workflow/office-c-1000-001/formal/plots/training-reward.png) · [算法性能对比图](results/workflow/office-c-1000-001/formal/plots/algorithm-metrics.png) · [种子稳定性对比图](results/workflow/office-c-1000-001/formal/plots/seed-comparison.png) · [原始统计](results/workflow/office-c-1000-001/formal/summary.json)

## 6. 独立验证与验收证据

独立 Critic 复算了六次拟合的逐步奖励、更新数和截断边界，还重载了末端权重，复算了四种策略在同一留出集上的计数、分层得分与三组配对统计。69 个归档文件的指纹一致。三个 CPPO 权重已通过第四章现有加载器逐项回放五类工单的策略概率和动作。三张图均可读取。

[方案审查](results/workflow/office-c-1000-001/plan_review.json) · [小测复核](results/workflow/office-c-1000-001/smoke-review.json) · [正式复核](results/workflow/office-c-1000-001/formal-review.json) · [归档清单](results/workflow/office-c-1000-001/formal/manifest.json)

## 7. 错误及修正记录

独立小测用副本注入错误续值位置及跨回合切换标记，校验器均成功拦截，原始证据指纹复核一致。正式运行无待修正反馈。[反馈台账](FEEDBACK.json)

## 8. 不确定性与局限性

工单完整观测包含当前类别，CPPO 还使用与类别确定对应的原型信号。两种策略的输入表征和网络不同，实验衡量的是两套既有配置的表现。三组拟合共享同一留出集，标准差描述拟合种子间差异。样本量与观察到的种子差异不足以确认 CPPO 具有稳定优势。

第三章动态雷达基线为 **BLOCKED**。公开输入保留历史动态短测记录，本地历史可定位入口候选。审计范围缺匹配的完整观测权重和留出评测清单。恢复雷达复跑需要成套的动态入口、配置、权重及留出轨迹标识。本阶段的结论适用于合成工单。[基线核验](results/workflow/office-c-1000-001/baseline_audit.json)

## 9. 复现方法

保留了 [训练日志](results/workflow/office-c-1000-001/formal/run.log)、逐步数据、更新记录、权重、训练轨迹和留出轨迹。[训练及绘图复现入口](PLAN.md#复现命令)

独立复算已封存的正式结果，在运行目录中生成新的复核报告。

```sh
r=results/workflow/office-c-1000-001
.venv/bin/python -B -m scripts.verify_office_scheme_c_1000ep --stage formal \
    --input-dir "$r/formal" --report "$r/formal-replay-review.json"
.venv/bin/python -B -m scripts.agent_workflow check --final
```

第四章工单实验通过 `scripts.chapter4.baseline.load_frozen(path, pair)` 加载 [1701](results/workflow/office-c-1000-001/formal/fits/cppo--1701/complete_cppo.pt)、[1702](results/workflow/office-c-1000-001/formal/fits/cppo--1702/complete_cppo.pt)、[1703](results/workflow/office-c-1000-001/formal/fits/cppo--1703/complete_cppo.pt) 权重，`pair`依次为 `0`、`1`、`2`。使用 [tracks](results/workflow/office-c-1000-001/formal/tracks) 下的三个 `capped_age--holdout-*.npz` 及同一份配置和 [特征原型](results/workflow/office-c-1000-001/formal/prototypes.npz)。

## 10. 最终状态

PASS
