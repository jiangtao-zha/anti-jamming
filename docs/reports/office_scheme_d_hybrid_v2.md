# 方案 D · 五类工单联合动作实验

**连续预算已进入执行、奖励和更新链路。** 联合 CPPO 三组种子均学到了五类派单，但资源分配收益在种子间反转。固定预算 Standard PPO 的平均奖励最高，联合 CPPO 的平均完成率最高。

## 环境与对照

基于 `task/chapter3-hybrid-action-restore` 的 `146b653`。沿用方案 D 的 15 个类别与持续时间组合状态、转移矩阵和原始训练轨迹。五类工单、原有 CNN/MLP 特征提取器、共享 Actor 和 Critic 保持原结构。联合 CPPO 启用原有形式的标量均值和对数标准差头。纯离散 CPPO 与 Standard PPO 执行所选部门的固定预算。联合和离散 CPPO 的共享网络初始参数对三个种子逐项核对一致。

每张工单需要的分钟数由所属类别的三角分布生成。该分布和每个部门的预留范围是本实验的建模假设。两组离散策略使用同一公开默认值，为正确部门对应工单工时的第 80 百分位。工时独立于策略采样，策略输入仍为原有类别编码和相应原型。预留容量用于当张工单，派单与预算均不影响后续类别。

| 工单 | 正确部门 | 工时下限、众数、上限 | 可预留分钟范围 | 固定预算（分） |
| --- | --- | --- | --- | ---: |
| 报销 | 财务 | 5、8、14 | 2–18 | 10.71 |
| 休假 | 人事 | 3、5、9 | 2–12 | 6.81 |
| 门禁 | 设施 | 6、10、18 | 2–22 | 13.62 |
| 合同 | 法务 | 12、20、36 | 5–44 | 27.24 |
| 账号 | IT | 4、8、16 | 2–20 | 11.62 |

正确派单时，处理量取所需工时和预算的较小值。错误派单的有效处理量为零。三种策略的当步奖励均为 **0.7 × 完成标记 + 0.3 × 完成比例 − 0.015 × 预留分钟数**。工时分布与容量成本固定后再训练。

联合策略用显式高斯标准差采样。原始高斯样本与所选部门随轨迹存储，执行时经 tanh 映射到该部门的分钟范围。重算同一动作概率比时，固定变换的雅可比抵消。正确处理了每回合第 8 步的非终止截断及第 16 步的终止。

## 有效性预检

25 种工单与部门组合各扫 41 个预算，共 **1,025 点**。对五类正确派单，均观察到预算欠缺时的部分处理、达到工时后的完成，以及继续增加预算时的额外成本。5 项单元测试和 3 次各 24 回合的短训练通过，覆盖分钟域密度、端点概率比、固定预算、完整轨迹和连续头更新，随后启动正式训练。[预检记录](../../results/workflow/office-scheme-d-hybrid-v2/preflight/preflight.json) · [参数扫描原始数据](../../results/workflow/office-scheme-d-hybrid-v2/preflight/parameter_scan.csv)

## 正式结果

三组配对种子为 `(42,1701)`、`(43,1702)`、`(44,1703)`。每个策略从头训练 3,000 回合，每回合 16 步，每 8 步更新，学习率 0.0001。每次拟合实际做 6,000 次 PPO 更新和 18,000 次 Adam 更新。全部策略共用原有的 191 条留出轨迹（3,056 步），并使用同一套留出工时。第 3,000 回合权重采用确定性动作评价。复载 9 组权重后，27,504 条留出记录一致，432,000 步训练奖励可从保存的动作复算。正式拟合累计约 208 秒。[配置](../../results/workflow/office-scheme-d-hybrid-v2/formal/config.json) · [复验](../../results/workflow/office-scheme-d-hybrid-v2/verification.json)

| 方法 | 留出每步奖励 | 派单正确率 | 工单完成率 | 平均预留分钟 |
| --- | ---: | ---: | ---: | ---: |
| 联合 CPPO | 0.6165 ± 0.0692 | 100.00% | 87.28% ± 11.14 pp | 18.67 |
| 纯离散 CPPO | 0.3965 ± 0.2328 | 67.62% ± 29.40 pp | 54.42% ± 23.56 pp | 12.23 |
| 固定预算 Standard PPO | 0.6507 ± 0.0000 | 100.00% | 80.30% ± 0.00 pp | 13.72 |

表中离散程度为跨种子样本标准差，pp 为百分点。保持联合 CPPO 的派单选择，只替换该动作的预算，就能分离资源分配对奖励的贡献。

| 种子 | 联合 CPPO 奖励 | 纯离散 CPPO 奖励 | Standard PPO 奖励 | 同派单下，学习预算减固定预算 |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0.5644 | 0.1936 | 0.6507 | −0.0863 |
| 43 | 0.5900 | 0.6507 | 0.6507 | −0.0607 |
| 44 | 0.6951 | 0.3453 | 0.6507 | +0.0444 |

- **资源分配。** 联合 CPPO 在留出集平均多完成 6.98 个百分点的工单，同时每张单多预留 4.95 分钟。服务收益平均增加 0.0400，容量成本增加 0.0742，所以相对 Standard PPO 的净奖励为 **−0.0342 ± 0.0692**。种子 42 的账号工单只预留 4.34 分钟，完成率 **0.31%**。种子 43 的报销完成率为 **20.12%**。种子 44 五类均完成，且平均每单有 8.95 分钟预留未使用。
- **联合决策。** 联合 CPPO 相对纯离散 CPPO 平均提高 **0.2200** 奖励/步。保持固定预算评估两者时，派单差异贡献 **+0.2542**，学习预算贡献 **−0.0342**。两个纯离散种子的末点派单准确率为 42.60% 和 60.24%，另一组为 100%。因此平均提升主要对应派单表现。
- **收敛与稳定性。** 联合 CPPO 的训练采样奖励从最初 100 回合的 **0.1971** 升至最后 100 回合的 **0.6403**。纯离散 CPPO 从 **0.3082** 到 **0.5195**，Standard PPO 从 **0.0915** 到 **0.6067**。留出中 Standard PPO 三组结果相同，联合 CPPO 的派单一致、预算结果仍依赖种子。预算表现只验证了类别条件下的资源分配。工时未进入策略观测，按单复杂度调配能力仍无证据。

## 结果与复现

| 产物 | 文件 |
| --- | --- |
| 训练收敛 | [PNG](../../results/workflow/office-scheme-d-hybrid-v2/plots/01_training_curves.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v2/plots/01_training_curves.pdf) |
| 留出奖励与预留预算 | [PNG](../../results/workflow/office-scheme-d-hybrid-v2/plots/02_heldout_and_budget.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v2/plots/02_heldout_and_budget.pdf) |
| 参数有效性 | [PNG](../../results/workflow/office-scheme-d-hybrid-v2/plots/03_parameter_effect.png) · [PDF](../../results/workflow/office-scheme-d-hybrid-v2/plots/03_parameter_effect.pdf) |
| 实验数据 | [配对统计](../../results/workflow/office-scheme-d-hybrid-v2/summary.json) · [训练记录](../../results/workflow/office-scheme-d-hybrid-v2/training_curves.csv) · [逐种子留出](../../results/workflow/office-scheme-d-hybrid-v2/heldout_metrics.csv) · [逐类预算](../../results/workflow/office-scheme-d-hybrid-v2/budget_by_ticket.csv) |
| 复验材料 | [训练日志](../../results/workflow/office-scheme-d-hybrid-v2/formal/run.log) · [测试日志](../../results/workflow/office-scheme-d-hybrid-v2/preflight/unit_tests.log) · [权重和原始轨迹](../../results/workflow/office-scheme-d-hybrid-v2/formal/fits/) |

```sh
.venv/bin/python -B -m unittest discover -s tests -p 'test_office_scheme_d_hybrid_v2.py' -v
run_dir=$(mktemp -d /tmp/office-d-hybrid.XXXXXXXX)
.venv/bin/python -B -m scripts.office_scheme_d_hybrid_v2 preflight "$run_dir/preflight"
.venv/bin/python -B -m scripts.office_scheme_d_hybrid_v2 train "$run_dir/formal" --preflight "$run_dir/preflight/preflight.json"
.venv/bin/python -B -m scripts.analyze_office_scheme_d_hybrid_v2 "$run_dir"
.venv/bin/python -B -m scripts.plot_office_scheme_d_hybrid_v2 "$run_dir"
```
