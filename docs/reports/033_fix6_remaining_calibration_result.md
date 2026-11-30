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
