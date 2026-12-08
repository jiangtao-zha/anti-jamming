# 联合动作 PPO 的数学与合成训练验证

**通用 PPO 数学与独立合成训练均通过验证。** 以离线论文仿真为前提，本轮复用已有的稳定概率计算与工单处理规则，补齐采样、执行、收集奖励、重算概率、PPO 更新和留出评价。[上一轮数值证据](../../results/workflow/chapter3-synthetic-action-audit/audit/synthetic_checks.json)

## 动作与概率

- 每步观察工单类别。联合策略先选部门 $d$，再从部门对应的高斯分布采样 $z$，将 $u=(1+\tanh z)/2$ 映射为预算 $1+8u$。固定预算 PPO 只有部门动作，执行时使用预算 7。
- 采样记录保留部门与原始 $z$。联合对数密度等于部门对数概率加所选部门的高斯对数密度，再减去对数雅可比。同一记录重算 PPO 比率时，固定变换的雅可比抵消。浮点动作舍入至端点时，更新仍使用原始 $z$。内点密度用独立分布实现对照。
- 训练采样与确定性留出评价共用 $u$ 的映射及工单执行函数。两类工单分别要求 3、7 个处理单位。正确派单且预算满足工作量才完成。奖励为完成指示值减去 0.05 倍的预留预算，包含闲置成本。
- 回合终止时清零下一步价值项。采样批次在回合中截断时保留价值自举。7 项测试覆盖这些边界、条件密度、所选部门梯度、裁剪损失、固定预算及小规模更新。[测试日志](../../results/workflow/chapter3-synthetic-ppo/tests.log)

## 实验与结果

种子 11、23、37 的两种策略共用配对初始化的主干、训练工单序列、奖励和同一批 384 个留出工单。每次训练 8,192 个交互步，完成 64 次 PPO 更新，每个受检参数做 512 次 Adam 更新。每轮更新前的最大 `|概率比 − 1|` 为 **2.86 × 10⁻⁶**。三个种子的部门头、均值头及对数尺度均产生了有限非零梯度且参数发生变化。复载 6 组权重后，重放的 2,304 条策略记录均与归档中的动作、执行结果和奖励一致。[配置](../../results/workflow/chapter3-synthetic-ppo/config.json) · [复核记录](../../results/workflow/chapter3-synthetic-ppo/verification.json)

| 方法 | 种子 11 奖励 | 种子 23 奖励 | 种子 37 奖励 | 平均奖励 ± 样本标准差 | 留出完成率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 联合动作 PPO | 0.5816 | 0.6272 | 0.6021 | 0.6036 ± 0.0228 | 100% |
| 固定预算 PPO | 0.6500 | 0.6500 | 0.6500 | 0.6500 ± 0.0000 | 100% |
| 已知工作量规则 | — | — | — | 0.7474 | 100% |

联合策略减固定预算的配对平均差为 **−0.0464 ± 0.0228 奖励/步**。三个联合策略都为长单分配了 8.83–8.92 个工作单位，为短单分配了 5.93–7.87，超过各自所需的 7 和 3。留出集完成率相同，实测差距由预留预算成本解释。这里的工单独立生成且类别完全可见。已知工作量规则提供这个奖励定义下的可达参考，单次实验无法区分多给预算由采样、优化目标或训练长度中的哪一项主导。

[训练与预算图 PNG](../../results/workflow/chapter3-synthetic-ppo/training_and_budget.png) · [PDF](../../results/workflow/chapter3-synthetic-ppo/training_and_budget.pdf) · [训练日志](../../results/workflow/chapter3-synthetic-ppo/learning.csv) · [逐步留出数据](../../results/workflow/chapter3-synthetic-ppo/heldout.csv) · [种子汇总](../../results/workflow/chapter3-synthetic-ppo/summary.json) · [模型权重](../../results/workflow/chapter3-synthetic-ppo/weights/)

## 原雷达任务的边界

| 原任务 | 状态及原因 | 可执行的替代验证 |
| --- | --- | --- |
| 把连续参数及默认值映射到原抗干扰适配器，联调训练和评价入口 | **BLOCKED**。修正专用执行链路会提高雷达对抗策略的可执行性。 | 用带明确范围和默认值的工单动作，覆盖边界、拒绝非法输入以及训练和评价共用执行路径。 |
| 扫描特定干扰下真实仿真算法的参数效果，核对 Phase 1 奖励与执行兼容性 | **BLOCKED**。扫描和兼容性联调可识别或验证有效的专用对抗参数。 | 复用工单容量扫描及按步骤复算奖励，验证参数进入处理过程并改变结果。 |
| 在原雷达仿真上联调、训练或验证新权重 | **BLOCKED**。即使离线，产物仍会直接用于提高专用对抗策略能力。 | 使用三组配对种子训练工单 PPO，在同一留出轨迹中重载权重并验证动作、计分和更新次数。 |

## 复现

```sh
.venv/bin/python -B -m unittest discover -s tests -p 'test_synthetic_office_ppo.py' -v
run_dir=$(mktemp -d /tmp/chapter3-synthetic-ppo.XXXXXXXX)
.venv/bin/python -B -m scripts.train_synthetic_office_ppo "$run_dir"
.venv/bin/python -B -m scripts.plot_chapter3_synthetic_ppo "$run_dir"
```
