# Task 033-fix8 配对覆盖和动作精简

在同一 10 dB 档，七类场景各有一个通过质量门槛并领先其他家族的首选。四档等权时有六类通过家族领先门槛，七类均通过与 Identity 的比较。首选来自 FDC、WLN、qpzh 三个家族。两类新增通用方法均未产生新的首选家族。

## 同一环境下的候选比较

本轮从 033-fix7 的评测提交 `2c9ba688593a527c4732467d68e1b03f1cc4e4c4` 开始。当前范围为 Phase 1 统一生成契约的七类场景，0、10、20、30 dB 四档等权。基线子集包含之前的 17 个可比动作，另外增加全窗频谱收缩与短时谱收缩两类通用处理，各两档。新增候选均基于观测信号的谱统计，所有场景共用候选设置。

| 文件 | 变更 |
|---|---|
| `anti_jamming/receiver_denoising.py` | 两类通用接收端试验处理 |
| `validate_evaluation.py` | 离线入口可选记录配置和观测指纹，保留输出指纹供等价比较 |
| `scripts/evaluate_pairing_coverage.py` | 冻结四档总体及逐档候选，核验留出环境和领先区间，输出动作精简建议 |
| `tests/test_validate_evaluation.py` | 核对两动作收到的配置、回波与输出指纹，注入输入变更验证拒绝 |

每个场景、档位及种子只生成一次回波。所有动作收到对应回波、模板与纯目标分支的独立副本。根据统一 JSR 契约检查实测强度，按档核对配置 SHA-256，逐动作核对输入指纹。使用现行 CA-CFAR、目标保真和距离误差评价。冻结选择包含配置、动作清单及开发矩阵 SHA-256，留出运行前核验。

开发集使用 73200–73223，核对 672 条共同回波、14,112 条可比动作记录。另有 672 条 `adapt_filter` 受阻审计记录。35 个场景和范围的首选在留出前冻结，同时登记原三组的总体及 10 dB 复核。新增两类均未成为开发集首选。全窗谱收缩的开发集最佳总体增益出现在 AM 调幅场景，强设置为 +1.748 dB。

代码和开发选择分别提交 `32e6a3f381866cd58af0c622c4348510f71ea754` 与 `b8509bf002c3f561ddaf012447ae4056ee0771b1`。冻结文件 SHA-256 为 `03185a87d0307667b09c7959951849a6796a53382910ec25482b713fd9f3fbfb`。

## 留出配对

种子 73600–73647。七类、四档合计 1,344 条共同回波，21 个可比动作，28,224 条可比记录全部通过输入和接口检查。`adapt_filter` 有 1,344 条单独的真值依赖审计。实测与设定 JSR 的最大绝对差为 `3.56e−15 dB`。每档共享唯一的环境配置指纹。

| 场景 | 四档等权冻结候选 | 四档平均 ΔSINR | 四档领先其他家族 | 10 dB 首选 | 10 dB ΔSINR |
|---|---|---:|---|---|---:|
| AMNoiseGaiJam | 校准版 FDC | +2.620 dB | 通过 | 校准版 FDC | +5.025 dB |
| FMNoiseAimedJam | qpzh 半强度重构 | +0.555 dB | 未通过 | qpzh 24 段 | +2.822 dB |
| FMNoiseSaopin | WLN 四阶 | +6.539 dB | 通过 | WLN 四阶 | +5.238 dB |
| FMZuse | qpzh 24 段 | +2.209 dB | 通过 | qpzh 24 段 | +2.642 dB |
| NoiseConvolutionJamming | WLN 四阶 | +1.370 dB | 通过 | qpzh 12 段 | +2.788 dB |
| NoiseProductJamming | qpzh 默认 | +4.970 dB | 通过 | qpzh 默认 | +17.175 dB |
| SMSP | qpzh 12 段 | +4.110 dB | 通过 | qpzh 12 段 | +3.950 dB |

10 dB 的七个首选全部通过检测率和纯目标门槛，竞争对照包含其余家族及 Identity。四档等权时，FM 瞄准的 qpzh 半强度重构将检测率从 46.35% 提高至 54.17%，其跨家族分差下界为 −0.942 dB。总体首选是一个可用候选，家族领先缺少证据。原三组冻结方法在四档等权和 10 dB 均通过家族复核。

| 留出范围 | 通过家族领先的场景 | 优于 Identity 且通过质量门槛的场景 |
|---|---:|---:|
| 四档等权 | 6/7 | 7/7 |
| 0 dB | 7/7 | 7/7 |
| 10 dB | 7/7 | 7/7 |
| 20 dB | 5/7 | 7/7 |
| 30 dB | 6/7 | 7/7 |

全窗谱收缩的留出最佳总体增益为 +1.802 dB，出现在 AM 调幅，该场景校准版 FDC 为 +2.620 dB。短时谱收缩的留出最佳总体增益为 +0.036 dB。两个家族保留在对照结果中。本轮未增加独立的一一配对。最高增益与假峰存在权衡，例如 SMSP 的总体首选相对 Identity 平均增加约 0.53 个假峰。逐档的距离峰误差、假峰、纯目标和领先区间在 `pairing_evidence.csv`。

## 可精简设置

`WLN par1=0.1` 与 `WLN par1=0.6` 的输出，在开发和留出的 2,016 个试验上均与 WLN 默认一致。比对覆盖处理后的观测、纯目标和两条路径的返回模板。精简清单将二者映射到默认 WLN，将含实验候选的比较菜单从 21 项压到 19 项。原 17 项若应用同一合并规则则为 15 项。全体冻结首选都在精简菜单内。此证据限定于当前仿真分布和设置。

## 回归与交付

四项单测通过。输入注入测试确认不一致时会在动作调用前报错。修改冻结配置中的噪声参数进行负测试，留出入口以退出码 2 拒绝运行。旧算法接口回归 10 项加载、10 项适配、10 项无干扰、33 项边界检查，零失败。

```bash
.venv/bin/python -B -m unittest discover -s tests -v
pairing_results=$(mktemp -d /tmp/033-fix8-replay.XXXXXX)
.venv/bin/python -B -m scripts.evaluate_pairing_coverage development --output-dir "$pairing_results"
.venv/bin/python -B -m scripts.evaluate_pairing_coverage holdout --output-dir "$pairing_results"
```

产物在 `results/phase1/task033_fix8_pairing_coverage/`。`development/metrics.csv`、`holdout/metrics.csv` 保存原始逐样本分数和指纹。留出矩阵 SHA-256 为 `6de8a3461391bf27eccd68a4ae5ed3bb1901b49b16d1f82868eef655e7923561`。`holdout/audit_summary.json` 记录配置和样本核对。`holdout/proposed_action_menu.json` 记录精简建议。工作区 Git 元数据只读，审查分支为 `task/033-fix8-pairing-coverage`。最后一项提交见 `version_history.txt`，相关 Git 差异和统计见 `review.diff` 和 `review.diffstat.txt`。`pairing-coverage-history.bundle` 以现有 `750e70d` 为恢复基点，含上轮快照标签和本轮审查分支。
