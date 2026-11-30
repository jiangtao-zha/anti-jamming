# Task 033-fix6 剩余场景校准记录

四类场景均完成参数校准和独立留出验证。SMSP 的 qpzh 校准收益最明显，四档等权时比原候选集最佳高 2.77 dB。FMZuse 和 NoiseConvolutionJamming 的总体改善均小于 0.02 dB，FMNoiseAimedJam 的总体候选未通过检测率门槛。新增独立算法家族配对为 0 组。上一轮三组的家族优势在新种子的总体和 10 dB 单档均复现。

## 第一步 固定上一轮结果并复跑基线

审查分支 `task/033-fix6-remaining-calibration` 从 `2520059b98d73812ee625d9c85ea2a5add3720be` 建立。实现提交 `f3152f4` 和报告提交 `2520059` 均保留在祖先历史。033-fix5 的开发选择和留出证据 CSV 随基线快照保存。

使用 71000–71023 号种子复跑七类、四档、原候选集，生成 4,704 条记录。4,032 次可比调用通过，672 条历史 `adapt_filter` 真值依赖记录保留供审计。两项评测单测通过。

| 待校准场景 | 四档等权第一及 ΔSINR | 10 dB 第一及 ΔSINR |
|---|---|---|
| FMNoiseAimedJam | WLN，+1.28 dB | qpzh，+2.79 dB |
| FMZuse | qpzh，+1.49 dB | qpzh，+2.62 dB |
| NoiseConvolutionJamming | WLN，+1.21 dB | qpzh，+3.09 dB |
| SMSP | WLN，+1.34 dB | qpzh，+3.51 dB |

逐样本输出为 `results/phase1/task033_fix6_remaining_calibration/baseline/metrics.csv`，SHA-256 为 `437c5c820dd184b77789f4c207d6527333e240e21b26f0375714eee54b4821f6`。名次摘要为同目录上层的 `baseline_winners.csv`。上轮 `holdout_evidence.csv` 的 SHA-256 为 `b991ff7c0f3c95cc648ee3e31be354fdf91edc51e0df232244d6a4f4ec1142d8`。

## 第二步 记录评测代码和参数对照

`validate_evaluation.py` 增加可选的额外接收端设置，使用已有输入白名单、纯目标分支和动作适配器。`scripts/calibrate_receiver_pairings.py` 声明 11 个额外设置，包含 4 个 WLN、2 个原版 FDC 和 5 个 qpzh 参数对照。原版与校准版 FDC 归入同一家族。`scripts/validate_receiver_pairings.py` 提供原有的配对 bootstrap，用于全候选、原候选和其他家族三个比较视角。

三项单测通过。新增测试覆盖额外设置的实际分发、输入真值隔离、重名拒绝及默认矩阵隔离。具体复跑命令记录在 `docs/tasks/033_fix6_remaining_calibration.md`。

## 第三步 冻结开发集候选

开发矩阵共有 12,096 条记录。11,424 次可比调用通过，另有 672 条历史真值依赖记录。扩展矩阵中原有动作的 ΔSINR、检测、目标保真、距离误差和假峰，与第一步在同一场景及种子下逐样本一致。033-fix5 的选择文件与留出证据也逐字节复现。

| 场景 | 四档等权首选及开发集 ΔSINR | 10 dB 首选及开发集 ΔSINR |
|---|---|---|
| FMNoiseAimedJam | WLN 四阶，+1.33 dB | qpzh 20 段，+2.84 dB |
| FMZuse | qpzh 8 段，+1.53 dB | qpzh 24 段，+2.62 dB |
| NoiseConvolutionJamming | WLN 四阶，+1.23 dB | qpzh 20 段，+3.27 dB |
| SMSP | qpzh 12 段，+4.12 dB | qpzh 12 段，+3.95 dB |

`frozen_candidates.json` 在生成留出矩阵之前提交，SHA-256 为 `db62f3d4d2547132a5657884fe65c79c4c9cad311feb01a1363bf4e259c47ae9`。其中开发逐样本矩阵的 SHA-256 为 `22769a5a63b5eff98202c9599bbd3d6148c00017e6c769e7620b49a9961acb99`。

## 第四步 用独立种子验证

留出使用种子 71400–71463，覆盖七类场景、四档和全候选集。生成 32,256 条记录，其中 30,464 次可比调用通过，1,792 条历史真值依赖记录保留供审计。冻结文件哈希前后一致。改动清单中的一个参数进行故障注入，运行器在创建留出目录前以退出码 2 拒绝执行。

四档等权。优势以新旧动作在同一观测上的配对差计算，原候选包含 Identity。检测率、距离误差及假峰的基线为 Identity。ΔSINR、原候选优势和纯目标变化均用 dB。

| 场景 | 冻结候选 | ΔSINR | 高于原最佳（95% 下界） | 检测率 | 纯目标变化 | 距离误差变化（单元） | 假峰数变化 |
|---|---|---:|---:|---|---:|---:|---:|
| FMNoiseAimedJam | WLN 四阶 | +1.299 | +0.043（+0.035） | 44.9% → 43.8% | +1.709 | −31.63 | −0.07 |
| FMZuse | qpzh 8 段 | +1.894 | +0.010（+0.001） | 62.9% → 75.0% | 约 0 | −5.21 | +0.20 |
| NoiseConvolutionJamming | WLN 四阶 | +1.244 | +0.014（+0.009） | 32.8% → 35.9% | +1.709 | −29.54 | −0.06 |
| SMSP | qpzh 12 段 | +4.105 | +2.770（+2.758） | 29.3% → 50.0% | 约 0 | +0.01 | +0.50 |

### 10 dB 的独立参数选择

| 场景 | 冻结候选 | ΔSINR | 高于原最佳 | 判定 |
|---|---|---:|---:|---|
| FMNoiseAimedJam | qpzh 20 段 | +2.770 dB | +0.026 dB | 通过家族比较。参数改善的下界为 −0.019 dB |
| FMZuse | qpzh 24 段 | +2.611 dB | +0.001 dB | 通过家族比较。参数改善的下界为 0 dB |
| NoiseConvolutionJamming | qpzh 20 段 | +2.357 dB | −0.154 dB | 参数与家族领先均未通过 |
| SMSP | qpzh 12 段 | +3.937 dB | +0.418 dB | 通过原候选和家族比较。检测率由 17.2% 升至 100%，假峰数持平 |

SMSP 的 qpzh 12 段在四个强度档分别通过对原候选集的比较。留出集的 8 段和 12 段在六项逐样本统计上相同，保留同一家族的并列证据。SMSP 在 20 和 30 dB 的平均假峰分别增加 1.02 和 1.00，FMZuse 的总体候选在 30 dB 增加约 0.91 个假峰。纯目标分支的保真判据约束参考峰幅度，假峰和距离误差按各档另外报告。各候选的资格以本次单脉冲、固定目标位置、单干扰仿真为限。

原三组的固定设置在四档等权和 10 dB 均通过原候选及跨家族比较。扩展后，原 WLN 与 qpzh 设置各有同族参数在本次留出集的平均 ΔSINR 更高。这两个设置的原始记录随 Git 历史保留。FrFT 继续作为既有比较对象，其他历史契约受阻场景列在任务文件中。

## 复跑与归档

Python 3.12.13、NumPy 2.4.5、SciPy 1.17.1。参数与拆分保存在 `frozen_candidates.json`，物理参数与指标实现取自现行 Phase 1 配置。下列命令在项目根目录和新输出路径执行。

```bash
calibration_results=$(mktemp -d /tmp/033-fix6-replay.XXXXXX)
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B validate_evaluation.py --include-calibrated-fdc --seed-start 71000 --seeds 24 --output-dir "$calibration_results/baseline"
.venv/bin/python -B -m scripts.calibrate_receiver_pairings development --output-dir "$calibration_results"
.venv/bin/python -B -m scripts.calibrate_receiver_pairings holdout --output-dir "$calibration_results"
```

三项单测通过。用 `utils.test_contract.run_correctness_regression` 在同一任务输出下完成 10 项加载、10 项适配、10 项无干扰和 33 项边界检查，共 0 个失败。完整决策表位于 `results/phase1/task033_fix6_remaining_calibration/holdout/pairing_evidence.csv`。留出逐样本 CSV 的 SHA-256 为 `94e2df468791342993a2a7af505c82e32e87638c7d14c07fa5515c04efb21ff2`，决策表的 SHA-256 为 `cde6477cf65b9ce2c0472d250b80db45123c384dd94717ada02d4fdb46cb6e75`。

| 阶段 | Git 提交 |
|---|---|
| 固定原配对并提交基线 | `d69c4f5` |
| 提交校准代码和调用测试 | `6a72e1f` |
| 提交开发矩阵与冻结设置 | `d400a6b` |
| 提交留出矩阵与报告 | `version_history.txt` 中的 `task/033-fix6-remaining-calibration` 分支末端 |

工作区 Git 元数据为只读。两轮分支及本轮三份逐样本矩阵、冻结参数和摘要均在独立审查副本提交，并导出 `calibration-history.bundle`。此 bundle 以项目已有提交 `750e70d62574113a800fb18e50b08a97bbc24a7e` 为恢复基点。任务代码和文档差异在 `review.diff`，全部文件的 Git 差异统计在 `review.diffstat.txt`。这些文件与 `version_history.txt` 都位于 `results/phase1/task033_fix6_remaining_calibration/`。
