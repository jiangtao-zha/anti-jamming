# Task 033-fix5 接收端候选配对验证

## 目标

测量现有公平评测中第一名的集中程度。在统一矩阵中加入 Task 034 已有的校准版频域对消，检查能否在三个不同场景中分别确认三个不同的首选动作。

## 必读文件

- `AGENTS.md` 与 `ROADMAP.md`
- `docs/tasks/033_evaluation_contract.md` 与 `docs/tasks/033_fix2_target_preservation.md`
- `docs/reports/033_fix3_evaluation_isolation_result.md` 与 `docs/reports/034_fdc_am_calibration_result.md`
- `validate_evaluation.py` 与 `utils/evaluation.py`

## 已知事实

现行矩阵使用七类场景、四个 JSR 档位及同一条观测上的 Identity 对照。旧版 `adapt_filter` 有仿真真值依赖。Task 034 给出校准版频域对消的固定设置，并记录了其在最强档的退化。当前默认矩阵只比较原版频域对消。

## 实施与边界

- 以默认矩阵复跑为基线。显式开启校准版频域对消时，将它作为额外动作应用到每一类场景与每一档强度。
- 变更范围限于离线评价入口、配对分析和交付记录。沿用场景生成、处理算法、输入白名单、评价指标和动作参数。
- 按四档等权的平均 ΔSINR 冻结开发集里的每类首选。若同一动作对应多类场景，选领先其他动作最明显的一类作为该动作的代表。
- 开发集使用种子 `42–61`。独立留出集使用 `63000–63063`。同 seed 在四档的结果作为一个重采样单元。样本按场景、强度及种子匹配。

## 验收标准

留出主判据为平均 ΔSINR 大于 `0.2 dB`，对其余所有动作的最小平均分差的配对 bootstrap 下界大于零，检测率至少与 Identity 相等，纯目标响应变化大于 `−1 dB` 且无 `TARGET_ERASED`。按总体及各强度档输出相同指标，同时记录距离误差和假峰数。三组配对需要三种不同动作在留出集分别通过，未达标结果保留在报告中。

## 测试命令

```bash
.venv/bin/python -B -m unittest discover -s tests -p 'test_validate_evaluation.py' -v
.venv/bin/python -B validate_evaluation.py --output-dir results/phase1/task033_fix5_pairwise_evaluation/baseline --seeds 20
.venv/bin/python -B validate_evaluation.py --include-calibrated-fdc --output-dir results/phase1/task033_fix5_pairwise_evaluation/development --seeds 20
.venv/bin/python -B scripts/validate_receiver_pairings.py --development results/phase1/task033_fix5_pairwise_evaluation/development/metrics.csv --output-dir results/phase1/task033_fix5_pairwise_evaluation
.venv/bin/python -B validate_evaluation.py --include-calibrated-fdc --output-dir results/phase1/task033_fix5_pairwise_evaluation/holdout --seed-start 63000 --seeds 64
.venv/bin/python -B scripts/validate_receiver_pairings.py --development results/phase1/task033_fix5_pairwise_evaluation/development/metrics.csv --holdout results/phase1/task033_fix5_pairwise_evaluation/holdout/metrics.csv --output-dir results/phase1/task033_fix5_pairwise_evaluation
```
