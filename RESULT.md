# 第四章 · V7 方案 D 冻结 CPPO 的 GRU 补偿研究

Task `CH4-D-GRU-CPPO-V1`，Run `chapter4-scheme-d-gru-cppo-v1`，Input `0438edf4c0cc93d48a1e0a95a5a4c125c6dd9fd5`。

**四阶段科学实验验收 PASS。** 本轮明确采用单 Agent；末节的 BLOCKED 只表示旧多 Agent 原生身份审批门禁不能真实登记，不是实验失败。详见[完整分析报告](docs/reports/chapter4_scheme_d_gru_cppo_v1.md)。

## 1. 任务目标

固定第三章五份3000回合CPPO，评价同一独立合成办公工单方案D在不完整观测下六种补偿方法的离散派单与连续预留决策，不重训CPPO、不改变环境。

## 2. 物理模型与假设

严格直接复用 V7/V6 方案D：五类工单、15组合状态、原矩阵/初始分布、需求及原评分、原动作/范围/观测。唯一变化是沿用第四章原缺测机制；仅限定合成办公工单，不跨域解释。18份核心文件和6份历史轨迹指纹及复生一致，矩阵元素差0。

## 3. 最终执行方案

四阶段依次执行和程序级独立验收，全部门禁通过。分别完整复现旧留出、评价缺测基线、15次GRU拟合及解析参考、联合决策归因绘图。所有方法共用第四章轨迹/需求/掩码，冻结权重和缓冲区。任务感知沿用 MSE+派单NLL，不新增连续目标，不引入 Standard PPO。详见 [PLAN.md](PLAN.md)。

## 4. 仿真参数与运行环境

五种子42/1701到46/1705。V7历史学习率0.0001/0.0003、分头裁剪、8步更新、batch8、3epoch、阈值0.5、3000回合第16步终止的归档模型。此次GRU窗口8、隐藏32、lr0.002、batch256、≤48轮验证早停，实际26–48轮、15次拟合43.42秒。沿用每种子100/80训练/验证回合，独立191测试回合×5掩码安排。CPU单线程，Python3.12.13/PyTorch2.12.0/NumPy2.4.5。固定[运行配置](results/workflow/chapter4-scheme-d-gru-cppo-v1/stage1/config.json)。

## 5. 仿真结果

V7原奖励0.661957±0.071122、正确率100%、完成率94.35%精确复现。新测试完整参考0.665851；完整缺测50%零填充降到0.339732，任务感知恢复至0.503129（恢复约50.1%的损失）。非零条件全部步，完整缺测普通/任务/解析分别0.568537/0.572055/0.575082；部分缺测零填充0.675488/任务0.610591，即类别仍可见时 GRU 不是最强方法。完整缺测步任务感知较普通派单+1.97百分点（5/5）、奖励+0.012755（4/5）、连续收益+0.002923（仅1/5正）；稳定综合和连续优势未建立。全部种子含最差种子45。详见[总结](results/workflow/chapter4-scheme-d-gru-cppo-v1/stage4/summary.json)及[完整报告与图集](docs/reports/chapter4_scheme_d_gru_cppo_v1.md)。

## 6. 独立验证与验收证据

阶段[1](results/workflow/chapter4-scheme-d-gru-cppo-v1/stage1/verification.json)、[2](results/workflow/chapter4-scheme-d-gru-cppo-v1/stage2/verification.json)、[3](results/workflow/chapter4-scheme-d-gru-cppo-v1/stage3/verification.json)、[4](results/workflow/chapter4-scheme-d-gru-cppo-v1/stage4/verification.json)均PASS。独立程序重载并复算旧V7 81,920个决策、新评价14,668,800个决策及6480个指标、2004个聚合行。15项只读测试通过；8张PNG/PDF图、全部15份GRU权重及模型冻结哈希通过。[最终科学验收](results/workflow/chapter4-scheme-d-gru-cppo-v1/scientific_acceptance.json)。单Agent无独立原生Critic身份，未登记虚假工作流审批。

## 7. 错误及修正记录

预检阶段通过GitHub逐字节传输已锁定V7中的缺失依赖，未改原环境。正式无环境、参数、数据或评分不一致。图1的科学计数色标与标题重叠，修复仅涉及绘图布局；保存[修复前后指纹](results/workflow/chapter4-scheme-d-gru-cppo-v1/logs/figure_layout_repair.json)和原验收证据，修复后复验PASS。旧原生工作流门禁记录在FEEDBACK.json，不伪装独立子代理。

## 8. 不确定性与局限性

五个既有模型共用一批191独立测试轨迹，不能把重复式掩码评价当成独立抽样；冻结连续头的偏差、原型类别冗余、有限历史与真实状态不可见限制收益。普通与任务感知未直接输出年龄状态，状态指标仅为五类原型恢复。未证明任务感知在完整缺测的综合及预算收益稳定优势；解析历史预测在切换更强。结论不能推广到其他环境或真实雷达。

## 9. 复现方法

按[PLAN.md](PLAN.md)和[报告第8节](docs/reports/chapter4_scheme_d_gru_cppo_v1.md)在V7子分支根目录用原.venv按阶段复跑，使用新目录。输出轨迹、掩码、原始动作/奖励、全部GRU权重、指标、图、验证日志及指纹清单。正式结果在隔离路径运行，未覆盖本地当前检出。远端发布 BLOCKED：GitHub 创建 blob/ref 均 403；SSH 22端口受限，HTTPS 代理不可达；本地 .git 只读。再次查询目标分支为空。发布重试时原墙钟预算耗尽，停止继续写入。已保存精确 V7 基线的完整本地提交资料及[发布阻塞证据](results/workflow/chapter4-scheme-d-gru-cppo-v1/publication_blocker.json)，不宣称已创建/提交/推送远端分支。

## 10. 最终状态

BLOCKED
