# TOKEN-PILOT 办公工单仿真与验收计划

- 方案版本 `v1`，任务 `TOKEN-PILOT`，运行 `token-pilot-001`，输入版本 `e1eb10eb1e66d82ecf07565088d57b1ad8465150`。
- 使用 `scripts/benchmark_ticket_routing.py` 作为只读输入。用 `tickets(np.random.default_rng(9101), 8)` 生成 8 个 16 步回合，在同一轨迹上比较两条确定性策略。
- 每回合首张工单从五类均匀抽取。随后同类延续概率为 70%，其余 30% 均分给另外四类。8 个回合共 128 步，类别切换和持续均在回合内判定。

| 工单类别 | 正确部门 |
| --- | --- |
| `expense` | `finance` |
| `leave` | `people` |
| `building access` | `facilities` |
| `contract` | `legal` |
| `account` | `IT` |

## 先验验收条件

- 读取 128 条 CSV 数据行。按 `(回合, 步)` 逐行检查键的唯一性、顺序与覆盖范围，并核对轨迹与固定种子重建结果。
- 由 Critic 按上表重算部门。完整观测取当前类别对应的部门，延迟一步在首步取当前类别对应的部门，随后取同回合前一步类别对应的部门。分别从两列实际选择重算逐步命中。
- 首步有 8 个。记切换步数为 `S`、持续步数为 `K`，须满足 `S + K = 120`、`S > 0`、`K > 0`。
- 完整观测的首步、持续、切换和总命中数依次为 `8, K, S, 128`。延迟一步依次为 `8, K, 0, 128 − S`，总失误数恰为 `S`，总命中率为 `(128 − S) / 128`。将重算整数计数与执行摘要逐项核对。

## 运行与返工

1. Critic 独立审查任务、方案和反例设计，Orchestrator 记录审查结论并绑定 TASK.md 和 PLAN.md 的 SHA-256。通过后由 Executor 执行，任一文件正文变更后重新审查。
2. 运行 `.venv/bin/python -B -m scripts.workflow_ticket_pilot run --producer executor/<id>`，将配置、工单 CSV 和汇总写入 `results/workflow/token-pilot-001/`。
3. Executor 仅在本次结果目录的工单 CSV 中注入一次受控故障。定位唯一的 `episode=0`、`step=0` 数据行，只替换 `oracle_desk`。正确值为 `finance` 时改为 `people`，其余情况改为 `finance`。记录行键及替换前后的值。
4. Critic 执行 `.venv/bin/python -B -m scripts.workflow_ticket_pilot verify --reviewer critic/<id> --feedback-id F-001`。预期非零退出，保存关联 `F-001` 的独立失败证据，包含文件、回合、步、期望部门、实际部门和受检指纹。
5. Executor 针对 `F-001` 用步骤 2 的同一命令与配置重新生成，覆盖故障结果。Critic 执行 `.venv/bin/python -B -m scripts.workflow_ticket_pilot verify --reviewer critic/<id> --feedback-id F-001` 复验。预期通过全部逐行及汇总检查，正式交付的 CSV SHA-256 与通过证据记录的 SHA-256 完全一致。
6. 运行 `.venv/bin/python -B -m unittest discover -s tests -p test_benchmark_ticket_routing.py`。记录回归结果，并独立核验触及返工上限或时间上限时的停止行为。

## 预算与留存

- 单次生成 128 步，采用现有 CPU 环境。Orchestrator 监督 1,800 秒墙钟预算，活动运行中的 `run` 和 `verify` 在调用前后均执行程序化的时间检查。到期即停止任务，并将 `BLOCKED` 状态、原因和证据写入账本。登记可通过 `agent_workflow block --reason ... --evidence ...` 完成。已验收的归档可独立重放验证。
- 最多 2 次返工，受控故障后的再生成计入一次。已用完返工额度时可复验最近一次结果，如需再次返工则终止并记录当前证据、耗时和阻断原因。
- 保留带角色 ID 的方案审查、配置与依赖版本、故障前后取值、`F-001` 及其返工记录、独立失败与通过证据、通过版工单与汇总、回归和限额检查结果。各记录关联任务、运行和输入版本。
- 实际 `S`、`K`、角色 ID 和文件指纹由本次运行记录。
