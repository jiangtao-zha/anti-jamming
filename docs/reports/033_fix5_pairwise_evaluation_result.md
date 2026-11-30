# Task 033-fix5 接收端候选配对结果

在 Phase 1 单脉冲仿真中确认了三组不同首选。四个 JSR 档等权汇总时，校准版 FDC、WLN 和 qpzh 分别在 AMNoiseGaiJam、FMNoiseSaopin 和 NoiseProductJamming 上领先同一动作集合中的全部其他方案。三组在共同的 10 dB 档也分别通过了配对判据。

## 当前基线与实际修改

默认公平矩阵复跑包含七类场景、四档 JSR、每档 20 个种子。按等权平均 ΔSINR 排名，WLN 在七类中拿到五个第一，qpzh 拿到两个。其中 FMZuse 上 qpzh 领先 WLN 约 0.00044 dB。原 `adapt_filter` 的真值依赖条目按现有规则标记为 `BLOCKED_ORACLE`。

| 文件 | 作用 |
|---|---|
| `validate_evaluation.py` | 增加校准版 FDC 的显式选项和种子起点选项。校准设置沿用 Task 034，并在所有场景和强度档统一使用。 |
| `scripts/validate_receiver_pairings.py` | 按场景、强度和种子匹配多动作结果，检查共同观测、重复记录和拆分泄漏，冻结开发集首选，输出留出验证及逐档诊断。 |
| `docs/tasks/033_fix5_pairwise_evaluation.md` | 记录范围、判据、数据拆分和复跑命令。 |
| `docs/reports/033_fix5_pairwise_evaluation_result.md` | 汇总基线、留出结果、实验范围和审查材料。 |

加入校准版 FDC 后，原有动作的 3,360 条记录在排除运行时间和内存统计后逐条相同。开发集用种子 42–61 按平均 ΔSINR 冻结每类首选。每个首选动作以开发集领先幅度最大的一类作为代表。留出集独立使用种子 63000–63063。对差值进行 2,000 次按种子配对重采样，汇总时同一 seed 的四档结果一起抽取。最小领先量取候选相对全部其他动作的最小平均分差，下界取其 bootstrap 分布第 2.5 百分位。

评价使用已有的 Phase 1 配置、干扰样本接口和接收端输入白名单。目标位置和干扰标签只用于评价与离线分组。处理函数对每个样本分别接收观测和模板的副本。固定候选通过的条件是平均 ΔSINR 大于 0.2 dB、领先下界大于零、实测检测率至少与 Identity 持平、平均纯目标响应变化大于 −1 dB，并且纯目标分支没有目标擦除。

## 留出结果

下表为每类 256 条留出观测、四档等权的结果。ΔSINR 和领先量单位为 dB。检测率以相同样本上的 Identity 为对照。

| 场景 | 首选 | ΔSINR | 次优 | 领先次优 | 领先下界 | 检测率变化 | 纯目标响应变化 |
|---|---|---:|---|---:|---:|---|---:|
| AMNoiseGaiJam | 校准版 FDC | +2.58 | WLN | +1.23 | +0.92 | 53.1% → 82.4% | −0.011 dB |
| FMNoiseSaopin | WLN | +6.78 | qpzh | +3.84 | +2.97 | 100% → 100% | +1.754 dB |
| NoiseProductJamming | qpzh | +5.11 | WLN | +3.22 | +2.29 | 33.2% → 52.3% | 约 0 dB |

在这三类等权的留出样本上，按已知场景选择对应动作的平均 ΔSINR 为 +4.83 dB。开发集上选出的最佳固定动作 WLN 在同一批留出样本上为 +3.34 dB，分差为 +1.48 dB。这里的场景标签用于估计方法选择的收益。

### 按强度分档

括号内为固定代表动作领先本档最强对手的平均分差，单位为 dB。每档每类 64 条留出观测。

| 配对 | 0 dB | 10 dB | 20 dB | 30 dB |
|---|---|---|---|---|
| AMNoiseGaiJam → 校准版 FDC | 通过（+2.01） | 通过（+2.22） | 通过（+0.93） | 未通过（−4.73） |
| FMNoiseSaopin → WLN | 未通过（+0.33） | 通过（+4.96） | 通过（+9.39） | 未通过（+0.63） |
| NoiseProductJamming → qpzh | 通过（+5.84） | 通过（+13.29） | 未通过（−0.25） | 未通过（−5.98） |

FMNoiseSaopin 的 WLN 在 0 和 30 dB 档的领先下界低于零。AMNoiseGaiJam 的校准版 FDC 与 NoiseProductJamming 的 qpzh 在 30 dB 相对 Identity 的 ΔSINR 分别为 −2.83 和 −5.09 dB。qpzh 在对应场景的四档平均假峰数增加约 0.34，高两档分别增加约 0.63 和 0.70。校准版 FDC 在 AMNoiseGaiJam 四档的平均峰误差增加约 0.65 个距离单元。结论适用于本次固定候选、单目标、单脉冲、单干扰的离线场景。RL 动作资格仍按项目阶段计划单独审查。

## 测试与输出

环境为 Python 3.12.13、NumPy 2.4.5、SciPy 1.17.1。物理参数、默认噪声和输入长度源于 `configs/phase1_radar.py`。算法参数源于 `validate_evaluation.py`，校准版设置与 Task 034 报告一致。矩阵和配对命令见同编号任务文件。

```bash
pairing_results=results/phase1/task033_fix5_pairwise_evaluation
.venv/bin/python -B -m unittest discover -s tests -p 'test_validate_evaluation.py' -v
.venv/bin/python -B validate_evaluation.py --output-dir "$pairing_results/baseline" --seeds 20
.venv/bin/python -B validate_evaluation.py --include-calibrated-fdc --output-dir "$pairing_results/development" --seeds 20
.venv/bin/python -B scripts/validate_receiver_pairings.py --development "$pairing_results/development/metrics.csv" --output-dir "$pairing_results"
.venv/bin/python -B validate_evaluation.py --include-calibrated-fdc --output-dir "$pairing_results/holdout" --seed-start 63000 --seeds 64
.venv/bin/python -B scripts/validate_receiver_pairings.py --development "$pairing_results/development/metrics.csv" --holdout "$pairing_results/holdout/metrics.csv" --output-dir "$pairing_results"
```

| 验证 | 结果 | 输出位置 |
|---|---|---|
| 默认矩阵复跑 | 3,360 条记录，2,800 个可比接口通过，560 条真值依赖审计记录 | `results/phase1/task033_fix5_pairwise_evaluation/baseline/` |
| 包含校准版 FDC 的开发集 | 3,920 条记录，3,360 个可比接口通过，560 条真值依赖审计记录 | `results/phase1/task033_fix5_pairwise_evaluation/development/` |
| 冻结代表动作 | 3 个动作、3 类代表场景。留出前后的选择文件 SHA-256 均为 `0923fe00e7b12abfbddb77e29c0458a23b8694aab958d8d2ddbefd10f51ad70e` | `results/phase1/task033_fix5_pairwise_evaluation/development_choices.csv` |
| 包含校准版 FDC 的留出集 | 12,544 条记录，10,752 个可比接口通过，1,792 条真值依赖审计记录 | `results/phase1/task033_fix5_pairwise_evaluation/holdout/` |
| 逐类及逐档配对 | 3 组代表动作在汇总和 10 dB 单档通过 | `results/phase1/task033_fix5_pairwise_evaluation/holdout_evidence.csv` |
| 编排正确性 | 两项输入隔离单测通过。配对分析拒绝重叠种子、缺失动作、重复动作和不一致的处理前指标 | `.venv/bin/python -B -m unittest discover -s tests -p 'test_validate_evaluation.py' -v` |
| 接口回归 | 10 项加载、10 项适配、10 项无干扰和 33 项边界检查，共 0 个失败 | `results/phase1/task033_fix5_pairwise_evaluation/correctness_regression/` |

## Git 审查信息

工作区基线为 `task/033-fix4-domain-crossover` 的 `750e70d62574113a800fb18e50b08a97bbc24a7e`。工作区 Git 元数据仅供读取，实施提交 `f3152f464f70b7ec491119f685ceeec80c504a0f` 位于独立审查副本的 `task/033-fix5-pairwise-evaluation`。完整任务差异和文件统计位于 `results/phase1/task033_fix5_pairwise_evaluation/review.diff` 与 `results/phase1/task033_fix5_pairwise_evaluation/review.diffstat.txt`。
