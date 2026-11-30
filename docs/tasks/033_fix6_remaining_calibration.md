# Task 033-fix6 剩余场景的接收端校准

## 目标与范围

逐一校准 Phase 1 统一矩阵剩余的四类场景：`FMNoiseAimedJam`、`FMZuse`、`NoiseConvolutionJamming`、`SMSP`。保留 033-fix5 的三组参考结果。每类给出四档等权和 10 dB 单档结果，并单独判断能否形成新的独立算法配对。

必读文件为 `AGENTS.md`、`ROADMAP.md`、`docs/tasks/033_fix5_pairwise_evaluation.md`、`docs/reports/033_fix5_pairwise_evaluation_result.md`、`docs/reports/phase1_blocked_issues.md` 和 `validate_evaluation.py`。

当前七类均采用统一 JSR 契约。`RGPO`、`ISDJ`、`SliceCombineJam` 属于既有暂缓范围。历史 `adapt_filter` 是真值依赖参考。FSTP 多脉冲、捷变策略及 Task 037 的 FrFT 动作资格沿用各自阶段结论。

## 实验顺序

1. 标记上一轮代码和报告提交。用 033-fix5 的候选集在 71000–71023 号种子上复跑七类基线。
2. 在相同样本上增加 WLN、原版 FDC 和 qpzh 的有限参数对照。各候选均参与七类场景和 0、10、20、30 dB 四档。基线动作的结果须逐样本一致。校准版 FDC 和 FrFT 使用既有参考设置。
3. 针对每类分别冻结四档等权和 10 dB 的首选。在开发集满足平均 ΔSINR 大于 0.2 dB、检测率至少与 Identity 持平、纯目标响应大于 −1 dB 且无目标擦除的候选中按平均 ΔSINR 选择，完全相同的结果优先沿用基线。Identity 用于缺少合格候选时的对照。FrFT 保留为比较对象。冻结文件记录每个候选的参数、所选动作、拆分和开发矩阵哈希。
4. 在 71400–71463 号独立种子上复跑完整候选集。验证固定候选相对原候选集、全候选集和其他算法家族的配对 bootstrap 分差，仍使用上一步的质量门槛。每个算法家族由其接收端方法定义，FDC 两版及同一方法的参数变体归入各自家族。
5. 复核原三组，仅在冻结候选对其他家族的领先下界大于零且通过质量门槛时记录家族优势。若家族已用于原三组，记录该场景的校准结果与重复关系。独立新配对要求不同方法家族和独立留出证据。

变更边界为离线评测调用、现有接收端参数、可复现记录与 Git 快照。场景生成、评价指标、适配器实现及 RL 接口沿用前序版本。场景及目标真值只用于评价与离线分组。

## 验收与复跑

每类报告校准前后差异、同族竞争、检测率、纯目标保真、距离误差和假峰，保存逐样本矩阵及冻结清单。统计判据与 033-fix5 一致，对重复家族和失败的档位保留原始结论。基线、代码、开发集冻结和留出结论分别提交。

```bash
calibration_results=results/phase1/task033_fix6_remaining_calibration
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B validate_evaluation.py --include-calibrated-fdc --seed-start 71000 --seeds 24 --output-dir "$calibration_results/baseline"
.venv/bin/python -B -m scripts.calibrate_receiver_pairings development --output-dir "$calibration_results"
.venv/bin/python -B -m scripts.calibrate_receiver_pairings holdout --output-dir "$calibration_results"
```
