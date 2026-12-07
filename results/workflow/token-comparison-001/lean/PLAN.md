# 固定办公工单试验

任务 TOKEN-PILOT，运行 token-pilot-001。采用已验收的 ticket-pilot-v1。

用原工单生成器在种子 9101 下生成 8 个 16 步回合。完整观测使用当前类别的部门。延迟策略首步使用当前类别，此后使用同回合前一类别。

Critic 先审阅本方案和 TASK.md，再由 Executor 执行。生成后在独立结果目录仅修改 (0, 0) 的 oracle_desk。若原值为 finance 则改为 people，否则改为 finance。Critic 独立验出非零退出、准确行键和摘要差异，Executor 用原命令重新生成，Critic 按相同规则复验。

- 生成 `.venv/bin/python -B -m scripts.workflow_ticket_pilot run --producer executor/<id>`。
- 校验 `.venv/bin/python -B -m scripts.workflow_ticket_pilot verify --reviewer critic/<id> --feedback-id F-001`。逐行核对 128 个键、部门、回合边界、切换和持续计数。完整观测全对，延迟策略只在切换时错。保留失败及通过指纹。
- 执行工单和工作流单元测试。按 TASK.md 的共同预算管理验收和返工。
