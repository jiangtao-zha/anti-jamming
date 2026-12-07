# 多 Agent 工作流开销对比

两条流程均完成同一工单试验、发现同一注入故障并通过独立复验。固定复跑的角色文档读取量减少 **82.8%**。可访问的会话记录中没有找到可归属于第四章运行或本次各原生角色的 Token 计量，因此 50% Token 目标仍待实测。

## 消耗来源

第四章归档保留 6 份独立审查记录、2 条关闭的反馈及 25 个进度时间点。方案反例、精度问题的复验与正式逐步重算提供了独立证据。可压缩的开销集中在每阶段回读通用说明、传抄身份和路径、人工整理状态与指纹，以及助理重复解释已经落盘的统计。先由脚本重算和校验，再由 Critic 质疑设计、诊断异常和审查关键证据。[第四章归档](https://github.com/jiangtao-zha/anti-jamming/tree/task/chapter4-gru-adaptation)

## 流程变化

| 模式 | 角色与流程 |
| --- | --- |
| 原框架与新版研究流程 | Planner 制定假设和验收。Critic 独立审查方案。Executor 执行，Critic 独立验收与复验。 |
| 新版固定工单复跑 | 由登记的模板生成方案，程序核对生成器、评分入口和工单测试的指纹。省去重写方案，保留 Critic 独立方案审查及 Executor 和 Critic 的执行、故障发现和复验。 |

角色只读移交指定的文件与增量证据。交接身份、已批准方案、反馈和限额由 `packet`、`plan-record`、`status` 提供。审查证据仍必须绑定实际审过的 TASK、PLAN 和产物字节。固定试点仅在明确选择 `ticket-pilot-v1` 且输入版本匹配时启用。程序校验角色标签和指纹，独立审查的实际内容仍由原生角色负责。

## 同任务实测

两轮使用同一台机器、种子 9101、8 个 16 步回合、同一生成器和验证器。两轮都修改第 0 回合第 0 步的 `oracle_desk`，把 `facilities` 改成 `finance`，随后从固定种子重新生成。两个独立审查者先定位同一行并报告 127/128，再复核全部 128 行和原始指纹，确认完整观测 128/128、延迟一步 98/128，首步、持续、切换分别为 8、90、30 行。两轮 CSV 在故障和修复两个阶段的指纹分别一致。共同回归 10 项均通过，新版另通过 2 项固定输入及旧版本签收回归。

| 指标 | 原流程 | 精简流程 | 变化 |
| --- | ---: | ---: | ---: |
| 原生角色阶段调用 | 6 | 5 | −16.7% |
| 主 Agent 发出的任务交接及动作澄清 | 7 | 5 | −28.6% |
| 角色读取任务内文档 | 43,298 B | 7,442 B | −82.8% |
| 跨角色重复读取同一版本文档 | 17,717 B | 2,868 B | −83.8% |
| 初始化到签收墙钟时间 | 360.4 秒 | 264.0 秒 | −26.8% |
| 两次生成和两次校验的进程耗时之和 | 2.47 秒 | 2.75 秒 | +0.28 秒 |
| 总 Token 和各角色 Token | 无可归属数据 | 无可归属数据 | 待测 |

| 角色 | 原阶段调用／读取 | 精简阶段调用／读取 |
| --- | ---: | ---: |
| Planner | 1／20,233 B | 0／0 B |
| Executor | 2／11,495 B | 2／3,150 B |
| Critic | 3／11,570 B | 3／4,292 B |

文档量统计原生角色确认读取的完整任务内文档。按路径和修订去重，自动注入的上下文、工具输出、代码、主 Agent 和模型缓存均在指标范围外。精简组另确认一次 4,798 B 的上层说明读取，计入后仍少 71.7% 的显式文档字节。墙钟包含调度与等待，每种流程仅运行一次。因此耗时差值描述本次试验，文档字节差值仅是 Token 的辅助指标。[原始阶段观测](../../results/workflow/token-comparison-001/observations.json) · [汇总](../../results/workflow/token-comparison-001/measurement.json) · [对比图](../../results/workflow/token-comparison-001/comparison.png)

## 后续使用

固定工单复跑采用精简路线。新算法、观测机制、数据或指标采用研究路线，按阶段传递局部上下文。先用固定输入的脚本跑成批低成本验证，给 Critic 留出审查假设、异常和边界条件的时间。科研任务的实际 Token 对照需要同模型和同缓存口径的角色级输入、缓存输入和输出计量。

```sh
trial_dir=results/workflow/token-comparison-001
.venv/bin/python -B -m scripts.workflow_token_benchmark summarize "$trial_dir"
.venv/bin/python -B -m scripts.workflow_token_benchmark plot "$trial_dir/measurement.json" /tmp/workflow-token-comparison.png
.venv/bin/python -B -m unittest tests.test_agent_workflow tests.test_benchmark_ticket_routing
```

归档的各路线包含 TASK、PLAN、FEEDBACK、结果、失败与通过证据、CSV、命令耗时和测试日志。归档收据内路径按运行时的 `results/workflow/token-pilot-001/` 记录，复验时在对应提交的临时副本按原路径放回。当前工作流的回归入口沿用 `scripts.agent_workflow check --final`。
