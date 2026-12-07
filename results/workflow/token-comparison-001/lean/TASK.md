# 任务 TOKEN-PILOT

- Task ID `TOKEN-PILOT`
- Run ID `token-pilot-001`
- Input version `e1eb10eb1e66d82ecf07565088d57b1ad8465150`
- Max fixes `2`
- Wall budget seconds `1800`

使用现有的独立工单 Markov 仿真，验证固定工单工作流的质量与开销。由 Orchestrator 维护本文件与活动运行状态。

## 验收标准

1. 方案经独立审查后，使用原工单生成器和部门规则，在种子 9101 下生成 8 个 16 步回合。
2. 完整观测选择在每一步正确。一步延迟策略在首步使用完整观测，在持续状态时正确，在类别切换时错误。逐行核验实际选择和计数。
3. 在本次独立结果目录人为损坏一条输出。保存独立失败证据，按结构化反馈返工，再从相同配置生成并复验正确结果。
4. 验证成功后确认受审数据指纹与正式交付一致。保留方案审查、失败和成功证据，运行回归测试并记录限额行为。

运行范围为本地独立工单。仿真依据是 scripts/benchmark_ticket_routing.py 和 tests/test_benchmark_ticket_routing.py，历史结论见 docs/decision_training.md。

- Fixed recipe `ticket-pilot-v1`
