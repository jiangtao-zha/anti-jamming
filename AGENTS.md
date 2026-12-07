# 仿真协作

Orchestrator 从 TASK.md 确定验收、预算和运行范围。新假设、算法、数据或指标走研究流程，由 Planner、Executor、Critic 分工。已登记的固定复跑可以省去 Planner。涉及新代码或科学判断时使用研究流程。

| 角色 | 读取和写入 |
| --- | --- |
| Planner | 读 TASK 与指定证据，写 PLAN。说明假设、对照、反例和复现命令。 |
| Executor | 读已批准 PLAN 和分派目标，只写实现与运行产物。 |
| Critic | 按阶段读指定方案、代码或证据。独立找反例并复算，审查对象只读。 |
| Orchestrator | 写 TASK、反馈、经验与交付报告，登记证据和状态。 |

原生交接使用 `agent_workflow packet plan|run` 的身份与路径，加一句动作。每阶段只读新增或变更材料。相关经验按需定位。结果返回结论、问题和证据路径，同一路径的数据只落盘一次。

1. Critic 独立审阅 TASK 与 PLAN。用 `plan-record` 绑定版本，Orchestrator 登记 `approve-plan`。变更方案需重新审批。
2. Executor 可成批运行已批准的低成本用例。保留种子、命令、原始数据和日志。Critic 独立验收原数据、结果和边界反例。
3. 按反馈目标返工，复验修订的文件指纹。状态与预算用 `status` 查询。程序要求闭环、独立审查及预算。验收登记 `accept`，最后运行 `check --final`。
4. 上一任务的账本与证据先随 Git 归档。RESULT 按验证器的十节模板写结论。经验只记录可复用的根因与措施。

反馈路由沿用程序定义。需求由 Orchestrator，模型由 Planner，实现由 Executor，验收由 Critic，流程由 Orchestrator。验证器修订交另一位独立审查者复验。
