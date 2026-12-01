# Task 033-fix9 对齐在线仿真评分并试跑 CPPO

## 目标和依据

从 033-fix8 的 21 个可比动作和统一环境开始。复用现有 CPPO 小规模拟合流程，在仿真器中实际执行固定动作，验证与离线结果是否一致，并用新种子检验表现。

必读 `AGENTS.md`、`ROADMAP.md`、`docs/tasks/033_fix7_policy_evaluation.md`、`docs/reports/033_fix8_pairing_coverage_result.md`、`rl_framework/evaluate.py` 和 `validate_evaluation.py`。旧在线入口使用不同的动作表，还按 SINR 阈值发放检测奖励。

## 对齐和运行

- 在线评测用独立的 Phase 1 入口。实际生成回波，构造与离线相同的信号状态，执行策略选择的固定设置，并实时调用 CA-CFAR 评分。奖励沿用 `ΔSINR + 2 × 检测成功`。设置与离线矩阵共用注册和分发。
- 所有 21 个可比设置可选，包括 Identity、原有两组等效 WLN，以及两类探索性处理。接口、上一轮实验和旧回合式入口的作用范围沿用各自版本。试跑限定为单脉冲、离散固定动作、仿真器内评测。
- CPPO 在 033-fix8 的 672 个开发样本上短拟合，沿用 033-fix7 的三个初始化种子和遍历预算。测试阶段固定权重。对照为 Identity 和 033-fix8 开发集冻结的总体配对规则。
- 同种子复放使用 1,344 条归档留出回波，核对配置、输入和对应动作的离线记录。独立测试使用种子 74000–74023，共 672 条新回波。两次测试均覆盖七类和四档强度，策略共用每条回波。离线矩阵在同种子测试中用于核对执行结果。

## 验收与复跑

预检用一个归档留出种子逐类逐档执行全部 21 个动作。正式复放记录匹配的样本及动作数，确认检测标志、ΔSINR、假峰、距离峰误差和目标保真一致。报告新种子下的 CPPO、冻结配对规则及 Identity 的奖励、ΔSINR、检测率、假峰和距离峰误差。按 CPPO 初始化种子报告波动。交付报告、逐样本结果和 Git 记录。

```bash
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m rl_framework.evaluate_phase1 --output-dir "$(mktemp -d /tmp/033-fix9-replay.XXXXXX)"
```
