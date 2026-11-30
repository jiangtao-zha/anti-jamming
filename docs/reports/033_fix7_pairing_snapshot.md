# Phase 1 干扰与抗干扰配对快照

本快照以校准记录提交 `0586abd6556fe4e857a8753831dcd8ce52782fec` 为基线。三组家族配对通过了四档等权汇总和 10 dB 单档留出验证。其余四类保留校准状态及证据，作为策略评测输入。

| 干扰场景 | 开发集冻结的总体候选 | 当前状态 |
|---|---|---|
| `AMNoiseGaiJam` | 校准版 FDC | 已验证家族配对 |
| `FMNoiseSaopin` | WLN | 已验证家族配对 |
| `NoiseProductJamming` | qpzh | 已验证家族配对 |
| `FMZuse` | qpzh 8 段 | 共用 qpzh 家族，参数改善 +0.010 dB |
| `NoiseConvolutionJamming` | WLN 四阶 | 共用 WLN 家族，参数改善 +0.014 dB |
| `SMSP` | qpzh 12 段 | 共用 qpzh 家族，参数改善 +2.770 dB，留出成绩与 8 段并列 |
| `FMNoiseAimedJam` | WLN 四阶 | 检测率低于 Identity，总体候选未通过 |

RGPO、ISDJ 和 SliceCombineJam 沿用 Phase 1 的暂缓范围。候选设置、开发和留出矩阵哈希及固定专家规则保存在 `results/phase1/task033_fix7_policy_evaluation/pairing_snapshot.json`。固定专家使用上轮留出之前冻结的七个候选，涵盖尚处校准阶段的条目。
