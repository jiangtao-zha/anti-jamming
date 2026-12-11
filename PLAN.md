# CH4-D-GRU-CPPO-V1 · 固定方案

输入提交和环境指纹来自 V7 的 `results/workflow/office-scheme-d-hybrid-v7/`。仅使用独立办公工单，不调用雷达仿真/评分。V6 原有 6000 回合扩展实验的第 3000 回合归档是本轮五个检查点；不使用第 6000 回合权重。第三章训练配置核对而不复跑。

## 固定实验设计和预算
- V7 原始 1024×16 测试逐步重放，只用来校验。源文件、原型、资源规格、15×15 转移矩阵、初始分布、6 份 V6 轨迹、5 份原始文件与张量 SHA-256、历史优化器组和每个 18000 更新步、归档前向、离散和连续输出、评分均比对。零缺测直接通过完整观测参考，不训练 CPPO。
- 严格调用 V6 `training_track` 生成 GRU 训集、V6 `bank` 生成验证/测试，并用同一 `dynamics.sample_states` 恢复审计用组合状态；不重新实现转移或需求/评分。采用旧 D/E 第四章预算：每个配对模型 100 个训练、80 个验证回合；所有种子共用 191 个新测试回合，五次掩码安排合并为 955×16 步。每回合 16 步。训练路径种子为 `120000+path`，验证为 `130000+path`，测试 `140001`，掩码根种子 `150001`（测试），训练/验证掩码为 `[路径种子,3042,场景索引]`。新随机流独立于 V7 和旧第四章。自然重复的类别轨迹保留；完整状态+需求事件不跨划分共享。任何测试数据不得进入训练、验证早停或模型选择。新测试需求随轨迹重复，同一掩码配对，各方法与各种子共用。
- 完全复用 `scheme_c.SCENARIOS`、`masks_for`、`missing.observe/history/last_observed/complete_with_gru`。0% 一场景；非零三档×随机、四种分隔连续长度，共15场景。缺测只遮蔽特征，部分缺测保留真实可见类别，完整缺测类别编码为零。上一有效帧与 GRU 仅填补信号特征；初始无历史时零补偿；不改类别输入维度。解析法复用已知 D 矩阵及 W=8 的历史类别后验，加权原特征原型。解析法不读取缺测真实类别或未来。完整观测时所有方法精确旁路、未缺测位置严格继承参考。
- 复用原 `TicketGRU`、`scheme_c.VARIANTS`（两者历史窗口8、隐藏32）、`run.missing_examples` 和 `run.fit_gru`。每个 V7 模型使用其初始化种子 42…46 配对；普通 GRU 共享一次拟合，任务感知 GRU 部分/完整缺测各拟合一次；总计15次，不搜索。学习率 .002、batch256、epochs≤48，原 `supplement.STOP` min_epochs16/patience8/relative=.001，按独立验证最小损失存档；普通为 MSE，任务感知按历史 `classification_loss` 为 MSE+离散派单 NLL，不新增连续参数训练目标。连续头的效果独立评估，不保证收益。所有 CPPO 权重和 buffer 在训练前后逐字节相同，只允许 GRU optimizer step。
- 所有方法按贪心离散头 + 连续头均值的原 `v6.greedy/squash_unit` 决策，用 `env.process` 原合法映射、实际需求和奖励。按区域/缺测率/模式/长度/种子/切换与持续统计。策略正确率为正确部门；状态预测为对补偿后的 CNN 特征最近原型所恢复的五类基本状态（与派单正确率区分；完整观测类别可见；GRU不显式输出15种年龄组合状态）。参数绝对差仅在正确派单上比类别理论最优分钟，另外报告全部位置的理论期望奖励差。连续独立收益 = 实际奖励减去在同一步、同部门、同需求的 V7 原默认预算奖励。总差分解为固定预算策略差+连续预算收益差。完成率和平均奖励以原公式，跨种子先各自统计再均值/样本标准差和最差种子；非零条件等权，不把重复掩码当独立回合。解析参考不预先要求胜负。暂不引入 Standard PPO。
- 预算 1800 秒、最多3次返工。不得增加训练规模或丢弃不利结果。运行各阶段前检查上一验收证据绑定的 SHA-256；失败保持日志、记录原因，基线不一致不修改基线。

## 命令及可证伪验收
以下在 V7 基础形成的新分支根目录用 `.venv` 执行，输出到新空目录 `r=results/workflow/chapter4-scheme-d-gru-cppo-v1`（复跑可指定其他新目录）。

1. `.venv/bin/python -B -m scripts.chapter4.scheme_d_gru_cppo_v1 phase1 "$r"`；`.venv/bin/python -B -m scripts.chapter4.verify_scheme_d_gru_cppo_v1 1 "$r"`：逐元素核对完整旧测试、模型 forward、0%旁路、合法动作和指纹。任一不一致禁止 phase2。
2. `.venv/bin/python -B -m scripts.chapter4.scheme_d_gru_cppo_v1 phase2 "$r"`；`.venv/bin/python -B -m scripts.chapter4.verify_scheme_d_gru_cppo_v1 2 "$r"`：轨迹和掩码独立重建、原始评分/独立公式复算、缺测与正常位置边界、配对与各场景覆盖。
3. `.venv/bin/python -B -m scripts.chapter4.scheme_d_gru_cppo_v1 phase3 "$r"`；`.venv/bin/python -B -m scripts.chapter4.verify_scheme_d_gru_cppo_v1 3 "$r"`：全部15份权重可重载、验证所选epoch最小损失、CPPO张量前后不变、未来/掩码反例测试、解析后验滤波复算，全部条件和五种子及评分重建一致。无需 GRU 获胜。
4. `.venv/bin/python -B -m scripts.chapter4.analyze_scheme_d_gru_cppo_v1 "$r"`；`.venv/bin/python -B -m scripts.chapter4.verify_scheme_d_gru_cppo_v1 4 "$r"`：从真实逐步数据重算各汇总/配对与八张图，验证输出和完整性；目标为科学实验验收，不以优势为门禁。

另外运行相关 V6/V7 和第四章测试。单 Agent 下验收是程序级独立重算（非原生独立评审 Agent）；旧工作流多 Agent 身份检查不伪造通过。根 RESULT/FEEDBACK 记录这一区分。
