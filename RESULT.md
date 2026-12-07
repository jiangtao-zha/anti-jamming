# WF-001 多 Agent 工作流验收

## 1. 任务目标

在保留现有仿真模块与历史结果的基础上，用原生 Planner、Executor、Critic 实跑方案审查、执行、反馈、返工和独立验收。试点运行 ID 为 `ticket-loop-001`。

## 2. 物理模型与假设

采用原有的独立工单离散马尔可夫模型。首步在五类工单中均匀采样，后续以 0.70 的概率保持同类。每类工单映射至唯一部门。完整观测使用当前类别，一步延迟使用同回合前一类别，首步使用当前类别。结论适用于此工单试点。

## 3. 最终执行方案

Planner 编写方案，Critic 复审 v2，Orchestrator 登记带指纹的批准。Executor 按同一代码和配置两次生成结果，Critic 分别验证注入故障的版本与修复版本。Orchestrator 按证据关闭反馈并验收。[批准方案](PLAN.md) · [原生角色运行记录](results/workflow/ticket-loop-001/execution_log.json)

## 4. 仿真参数与运行环境

种子 `9101`，8 回合，每回合 16 步，CPU 环境。Python `3.12.13`，NumPy `2.4.5`。基线输入为 `696813ddcca57604c62258f05ab998e9b37e140f`，实际执行版本为 `d18fa47ce976da2cde286c42e11f16e24e9a1801`。运行预算为 1,800 秒与两次返工。[运行配置和摘要](results/workflow/ticket-loop-001/summary.json)

## 5. 仿真结果

| 策略 | 首步命中 / 8 | 持续命中 / 90 | 切换命中 / 30 | 总正确率 |
| --- | ---: | ---: | ---: | ---: |
| 完整观测 | 8 | 90 | 30 | 128/128（100%） |
| 一步延迟 | 8 | 90 | 0 | 98/128（76.56%） |

128 条原始数据与分层计数逐行核对通过。[工单 CSV](results/workflow/ticket-loop-001/tickets.csv)

## 6. 独立验证与验收证据

Critic 首次返回退出码 1，定位第 0 回合第 0 步的错误部门。返工后同一验证返回退出码 0，恢复的 CSV 与注入前逐字节一致。Critic 在内存副本确认运行总计达到两次后，第三次修正请求得到 BLOCKED。完整回归共 30 项通过。[首次失败](results/workflow/ticket-loop-001/verify_failed.json) · [独立通过记录](results/workflow/ticket-loop-001/verify_passed.json) · [回归日志](results/workflow/ticket-loop-001/unittest.log)

## 7. 错误及修正记录

| 反馈 | 修正 | 状态 |
| --- | --- | --- |
| F-PLAN-001 | Planner 为两次验证补齐反馈关联，明确截止责任。Critic 复审通过，程序落实运行级返工上限 | CLOSED |
| F-001 | Orchestrator 只改动隔离 CSV 的一项部门。Executor 同配置重生，Critic 独立复验通过。正式 CSV 的指纹恢复到注入前 | CLOSED |

[反馈账本](FEEDBACK.json) · [故障注入证据](results/workflow/ticket-loop-001/fault_injection.json) · [防复发经验](LESSONS.md)

## 8. 不确定性与局限性

程序检查任务和方案指纹、角色标识区分、反馈状态迁移、运行级返工上限、操作边界的墙钟预算、证据指纹及最终 PASS 门槛。身份标识由调度者登记。真正的角色独立、文件写入纪律、模型假设和在途步骤的叫停仍由原生子代理与 Orchestrator 遵守。试点验证的是工单协作流程。

三份 TOML 与官方自定义角色字段一致，本机 `codex-cli 0.174.0-alpha.17` 严格启动配置检查通过。独立 CLI 的会话检查遇到本机权限限制，按 TOML 名称自动启动的行为仍未单独实测。端到端使用当前 Codex 会话的原生子代理，逐个读取对应角色文件执行。[本机配置核验](results/workflow/ticket-loop-001/codex-config-check.json) · [官方角色配置](https://learn.chatgpt.com/docs/agent-configuration/subagents#custom-agent-file-schema)

## 9. 复现方法

从 `feat/multi-agent-workflow` 的检出目录执行。复验命令重新生成期望的类别序列并核验已归档结果。

```sh
.venv/bin/python -B -m scripts.agent_workflow check --final
.venv/bin/python -B -m scripts.workflow_ticket_pilot verify --reviewer critic/replay --feedback-id F-001
.venv/bin/python -B -m unittest discover -s tests -v
git diff --stat 696813d..HEAD
```

## 10. 最终状态

PASS
