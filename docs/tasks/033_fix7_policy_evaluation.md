# Task 033-fix7 配对快照与离线策略对照

## 目标和依据

为上一轮干扰与抗干扰关系建立 Git 快照。检验 CPPO 在同一冻结矩阵上能否比 Standard PPO 和冻结配对专家获得更高留出奖励。

必读 `AGENTS.md`、`ROADMAP.md`、`docs/reports/033_fix6_remaining_calibration_result.md` 和 `rl_framework/{config,environment,ppo_agent,expert,utils}.py`。当前在线训练的动作表、连续参数和检测奖励基于旧入口。Phase 1 矩阵提供七类、四档和可比固定动作的逐样本结果。

## 实验设计和边界

- 用 Git 独立提交冻结配对汇总和清单。使用 033-fix6 的 17 个可比固定设置，含 Identity。两种 PPO 和专家共用动作集合及样本。
- 开发种子 71000–71023，共 672 个样本。留出种子 71400–71463，共 1,792 个样本。按同一个模拟样本键读取动作效果。CPPO 额外使用项目现有的 `(2, 1024)` 波形特征，Standard PPO 与专家使用干扰 one-hot。
- 每步计算 `ΔSINR + 2 × 检测成功`，检测使用当前矩阵的 CA-CFAR 指标。每条样本独立，采用项目已有 PPO 更新。两种 PPO 均使用三个初始化种子，预算为每种子 24 批，每批遍历 672 个开发样本，PPO 每批更新 3 轮。评测取贪心动作。
- 固定专家沿用留出之前冻结的总体配对。另用开发集构造一个每类固定动作的参照，量化类别标签所能支持的选择效果。留出结果只参与评分。
- 本轮变更限于离线策略基准和结果记录。训练入口、状态设计、动作实现和连续调参接口沿用项目版本。

## 验收和复跑

核验同一样本上的基准得分与矩阵记录一致，提交复跑入口和逐策略结果。比较平均奖励、ΔSINR、检测率和假峰。对每个初始化种子单独报告结果。奖励差用按仿真种子分组的配对 bootstrap，95% 下界大于零并且各初始化结果同向时，才判定为有稳定优势。

```bash
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m scripts.evaluate_pairing_policies --snapshot results/phase1/task033_fix7_policy_evaluation/pairing_snapshot.json --output-dir "$(mktemp -d /tmp/033-fix7-replay.XXXXXX)"
```
