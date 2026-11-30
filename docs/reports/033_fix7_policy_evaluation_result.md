# Task 033-fix7 配对快照和策略评测

本轮固定动作评测中，CPPO 的留出奖励高于 Standard PPO，低于冻结配对专家。三个初始化种子的比较方向一致。在三种主策略中，专家的平均 ΔSINR 和检测率最高，CPPO 的平均假峰数低于专家。

## Git 快照

配对状态提交 `6cab3e4609af13b1528a79e4b9e11a0e49aaf490` 单独打了标签 `phase1-pairing-snapshot-033-fix7`。汇总位于 `docs/reports/033_fix7_pairing_snapshot.md`，动作、矩阵哈希和冻结专家规则位于 `results/phase1/task033_fix7_policy_evaluation/pairing_snapshot.json`。评测代码提交 `e569ac9a5f332e6422903ebd157aade75fa95525`，审查分支为 `task/033-fix7-policy-evaluation`。

## 评测口径

评测延用 033-fix6 的七类、四个强度档和 17 个可比固定设置。CPPO 使用项目现有的归一化幅度、相位及干扰类别，Standard PPO 只看到干扰类别。专家直接执行配对快照中预先冻结的总体候选。另有一条只用开发集为每类选出最高平均奖励动作的固定规则。

比较限定为单步固定动作。奖励为 `ΔSINR + 2 × 检测成功`，检测使用矩阵中的 CA-CFAR。训练数据为 672 条开发样本。每个 PPO 初始化种子做 24 次遍历，每次 PPO 更新 3 轮，小批量为 96。初始化种子为 42、43、44。留出共 1,792 样本，PPO 使用贪心动作。输入只由既有观测预处理和类别构成。逐样本动作结果用于评分。

独立入口 `scripts/evaluate_pairing_policies.py` 复用当前 PPO 更新与专家查表。CPPO 的 CNN 投影层在第一次前向时才创建，评测代码在训练前把该层参数注册到优化器。此轮比较针对信号信息对固定动作选择的影响。原训练入口的混合连续参数与在线回合属于另一种评测口径。

## 留出结果

| 策略 | 平均奖励 | 平均 ΔSINR | 检测率 | 平均假峰数 | 平均距离峰误差（单元） |
|---|---:|---:|---:|---:|---:|
| CPPO | 4.233 | +3.051 dB | 59.13% | 0.459 | 100.54 |
| Standard PPO | 3.305 | +2.239 dB | 53.27% | 0.398 | 96.89 |
| 冻结配对专家 | 4.742 | +3.491 dB | 62.56% | 0.556 | 109.64 |
| 开发集类别固定规则 | 4.765 | +3.514 dB | 62.56% | 0.569 | 109.67 |

CPPO 相对 Standard PPO 平均奖励差为 +0.929，配对 95% 区间为 +0.870 到 +0.987，检测率高 5.86 个百分点。CPPO 相对冻结专家平均奖励差为 −0.509，配对区间为 −0.683 到 −0.341，检测率低 3.42 个百分点。区间按 64 个仿真种子分组重采样 5,000 次，每次保留该种子在七类、四档上的配对。区间反映留出样本波动。训练初始化的稳定性用下表单独呈现。

| 初始化种子 | CPPO 奖励 | Standard PPO 奖励 | CPPO 相对冻结专家 |
|---|---:|---:|---:|
| 42 | 4.680 | 3.318 | −0.062 |
| 43 | 4.693 | 3.327 | −0.049 |
| 44 | 3.327 | 3.269 | −1.415 |

在归档的留出得分上，若事后为每类挑一个固定动作，奖励上界为 4.775。若事后为每条样本挑动作，上界为 6.060。两项均为得分表的诊断值。固定专家与类别规则已接近类别固定上界。当前 CPPO 的部分种子接近专家，初始化 44 的收益明显降低。

## 测试和产物

Python 3.12.13、PyTorch 2.12.0、NumPy 2.4.5、SciPy 1.17.1。训练与留出共 2,464 条重建观测逐条通过 Identity 的 SINR、检测、假峰和距离峰误差一致性检查。单测 3 项通过。篡改矩阵哈希的负测试在数据加载前被拒绝。两种 PPO 的特征层参数均通过优化器注册核验。

```bash
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m scripts.evaluate_pairing_policies --snapshot results/phase1/task033_fix7_policy_evaluation/pairing_snapshot.json --output-dir "$(mktemp -d /tmp/033-fix7-replay.XXXXXX)"
```

输出根目录为 `results/phase1/task033_fix7_policy_evaluation/`。逐种子、逐类与配对区间保存在 `evaluation/`，日志为 `evaluation.stdout.txt`。工作区 Git 元数据只读，快照和评测保存在独立审查分支。`pairing-policy-history.bundle` 包含快照标签和评测分支，以本地项目的 `750e70d` 为恢复基点。最终报告提交见 `version_history.txt`。Git 差异及统计位于 `review.diff` 和 `review.diffstat.txt`。
