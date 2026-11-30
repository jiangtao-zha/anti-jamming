# Task 033-fix6 剩余场景校准记录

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
