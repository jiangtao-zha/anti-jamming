# 仿真协作工作流

## 启动与恢复

在仓库根目录开始。读取 TASK.md、ROADMAP.md 和 LESSONS.md 中适用于本任务的记录。再核对 PLAN.md、FEEDBACK.json 与 results/workflow/ 下当前运行的证据。历史任务的详细说明与报告在 docs/tasks/ 和 docs/reports/。

使用 Codex 原生子代理。Orchestrator 在当前线程，向 `planner`、`executor`、`critic` 分派工作。每次交接消息包含 **Task ID、Run ID、Input version、任务目标、预期输出**。等待被指派角色返回，再把可复查的证据路径与结论记入共享文件。重开会话时从共享文件恢复，避免依赖旧聊天内容。此工作流的可执行示例为独立工单数值仿真。

| 角色 | 输入 | 职责 | 输出 | 边界 |
| --- | --- | --- | --- | --- |
| Orchestrator | 用户任务、各角色消息和证据 | 固定验收与预算，调度、路由、检查交付 | TASK.md、FEEDBACK.json、LESSONS.md、RESULT.md | 保持独立评审，重大目标变动向用户确认 |
| Planner | TASK.md、现有模型、适用经验 | 核对假设，设计仿真与可证伪验收 | PLAN.md | 执行前交独立审查 |
| Executor | 批准的 PLAN.md、反馈和运行配置 | 实现、运行并修正 | 实现文件与当前运行产物 | 保持验收标准和原基线 |
| Critic | 同一输入版本、方案、实现和产物 | 独立审查，找反例并复验 | 评审结论、证据和反馈分类 | 审查时只读，验证器修正由另一位独立 Critic 复验 |

任务分派用原生消息。共享文档按上表单写者管理。Orchestrator 归档 Critic 的 JSON 验证证据并作为唯一写者推进 FEEDBACK.json。执行与审查不得同时改动同一产物。验证记录包含任务 ID、运行 ID、输入版本、不同的产生者和审查者身份、检查项、结论及被核对的文件指纹。

## 执行闭环

1. Orchestrator 写 TASK.md 并初始化一次运行。Planner 写 PLAN.md，说明现有业务约束、假设、实际命令、预算和可证伪的验收条件。
2. Critic 独立审查 TASK.md 和 PLAN.md。批准证据必须绑定二者的 SHA-256。方案或需求正文发生变化时重新登记审查。
3. Executor 在方案通过后运行。使用独立运行目录，保留输入版本、运行配置、随机种子、仿真输出、日志与原始数据。小规模验证通过后再扩大预算。
4. Critic 复查实际数据和验收条件，向 Orchestrator 报告失败证据或通过结果。归因暂不确定时记录可检验的假设。
5. Orchestrator 按下表指派修正。记录改动及待复验的文件指纹。独立验证通过才能关闭。最终通过证据须覆盖交付版本。
6. Orchestrator 写 RESULT.md，运行 `.venv/bin/python -B -m scripts.agent_workflow check --final`，保存结果和修改说明至任务分支。

| 反馈类型 | 修正人 | 目标 |
| --- | --- | --- |
| requirements | Orchestrator / Human | TASK.md |
| model | Planner | PLAN.md |
| implementation | Executor | 已分配实现，工单入口位于 scripts/ |
| validation | Critic / 独立复核 | tests/ |
| workflow | Orchestrator | AGENTS.md |

FEEDBACK.json 每项包含反馈 ID、任务及运行 ID、分类、描述、证据、根因或假设、负责人、目标、复验方法、状态和历史。正常状态为 `OPEN → FIXING → VERIFYING → CLOSED`。复验失败时由 Critic 退回 FIXING，记录新证据并重新评估根因。返工次数在本次运行的全部反馈中累计，达到上限后仍可复验最后一次修正。再需返工或墙钟预算到期时转入 BLOCKED。外部阻塞也须记录具体证据。预算由 TASK.md 固定。

## 经验与交付

修复后先检查能否固化为架构或接口约束，再评估自动检查、回归测试和可复用的流程。余下有适用范围的经验写入 LESSONS.md，链接 Feedback ID，写清现象、根因、修复与防复发措施。新任务读取相关经验。

RESULT.md 用顺序编号的十个二级标题。依次为任务目标、物理模型与假设、最终执行方案、仿真参数与运行环境、仿真结果、独立验证与验收证据、错误及修正记录、不确定性与局限性、复现方法、最终状态。末节单独写 PASS、FAIL 或 BLOCKED。保留测试日志及版本差异。最终结论以独立证据为准。

一套根文档只服务于一个活动运行。新任务先归档上一套根文档和结果到对应 Git 提交，并将活动的 FEEDBACK.json 移入上一运行目录，再填写 TASK.md、初始化新 Run ID。复核旧运行时使用该运行的提交恢复根文档。

原仿真和归档仍按 README.md 的路径使用。Python 沿用 .venv。新改动提交到任务分支，由用户决定合并和发布。
