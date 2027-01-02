# 雷达抗干扰仿真与强化学习框架

本项目包含雷达信号仿真、干扰与抗干扰模块、统一的离线评测，以及基于 PPO 的决策试验。各模块通过统一适配器组合测试，生成的样本和评分用于后续的单步与多步决策对照。

**新接手请先读[实验接续与复现指南](docs/reproduction/README.md)**。先用[只读核验脚本](docs/reproduction/check_archive.py)检查已有归档。V7 可指定新目录，V4 重新生成必须隔离输出。

## 当前进度与下次接续（2027-01-01）

**当前阶段为论文合稿与证据核对。** 第 3、4 章的方案 D 合成实验已完成，论文稿、技术档案及 11 张配图已整理。继续写作请从[论文材料索引](https://github.com/jiangtao-zha/anti-jamming/blob/task/chapter3-chapter4-research-summary-v3/论文材料索引.md)进入。论文稿基准为 `244263c`，独立材料包为 `d3f4393`，补充第三章 V3 记录后的索引为 `932653a`。

| 章节 | 论文正文与配图 | 合稿时需要保留的结论 |
| --- | --- | --- |
| 第 3 章 | [完整观测下的联合决策（5 图）](https://github.com/jiangtao-zha/anti-jamming/tree/task/chapter3-chapter4-research-summary-v3/第3章_论文材料) | 在默认预算下，同路由替换预算的平均收益为 +0.01751。固定预算提高 5% 或 10% 后，平均奖励排序反转。 |
| 第 4 章 | [不完整观测下的时序补偿（6 图）](https://github.com/jiangtao-zha/anti-jamming/tree/task/chapter3-chapter4-research-summary-v3/第4章_论文材料) | 整帧缺测时，固定决策器的任务感知 GRU 平均恢复 50.68% 的奖励损失，主要改善路由。部分缺测保留类别码时，零填充表现更好。 |

### 下次从这里开始

1. 在原工作机打开 `results/workflow/thesis-summary-worktree`。该目录已检出论文分支。其他机器可在克隆后执行 `git switch task/chapter3-chapter4-research-summary-v3`。先用 `git status -sb` 核对分支与本地改动。
2. 先读[绪论衔接说明](https://github.com/jiangtao-zha/anti-jamming/blob/task/chapter3-chapter4-research-summary-v3/docs/thesis/thesis_alignment.md)，再核对《第1章_绪论_论文排版稿》。重点区分预设离散参数组合与连续预算，并核对缺测标记、时间间隔是否实际输入模型。雷达抗干扰决策是研究背景，工单仿真结果不能推算雷达检测、测距或跟踪性能。
3. 在论文分支的 `docs/thesis/chapter3_thesis.md` 和 `docs/thesis/chapter4_thesis.md` 修订正文。核查公式与数据时查阅同目录的两份 `research_summary.md`。定稿后同步两套独立材料，保留章内相对图片路径。第三章技术档案中原列为待核的 V3 报告已找回，合稿时按材料索引补正。

### 主要分支

| 分支 | 用途 |
| --- | --- |
| `main` | 仓库默认入口，保留基础框架 |
| `feat/multi-agent-workflow` | 原工作机仓库根目录，维护实验协作与验收流程 |
| `task/chapter3-chapter4-research-summary-v3` | **论文写作主分支**，含正文、实验索引、技术档案和独立材料包 |
| `task/office-scheme-d-hybrid-v7` | 第三章正式评价与固定参数先验敏感性，基准 `0438edf` |
| `task/office-scheme-d-hybrid-v3` | 第三章独立验证试验，保留负面结果，基准 `522b8d8` |
| `task/chapter4-gru-adaptation` | 第四章早期 GRU 独立研究记录 |
| `task/chapter4-scheme-d-gru-cppo-v1` | 冻结 CPPO，检验历史补偿贡献 |
| `task/chapter4-scheme-d-gru-cppo-v2` | 比较冻结、局部解冻和全网更新 |
| `task/chapter4-scheme-d-gru-cppo-v3` | 比较随机初始化与继承权重，V3-D 为综合性能候选 |
| `task/chapter4-scheme-d-gru-cppo-v4` | 第四章统一独立测试与消融，基准 `eca808c` |

远端整理后保留以上 10 个分支。其余 25 个已合并的阶段分支可按 `archive/原分支名` 从[归档标签](https://github.com/jiangtao-zha/anti-jamming/tags)追溯。

## 多 Agent 工作流

在本分支的检出目录打开 Codex，提交一条任务即可启动。

> 按 AGENTS.md 用原生 Planner、Executor 和 Critic 完成接下来的仿真任务。运行独立验收并记录结果。任务是……

主线程负责调度。角色定义位于 `.codex/agents/`。进度分别写入 TASK.md、PLAN.md、FEEDBACK.json、LESSONS.md 和 RESULT.md。工具使用项目已有的 Python 环境，启动入口要求 Python 3.11 以上。

```sh
.venv/bin/python -B -m scripts.agent_workflow --help
.venv/bin/python -B -m scripts.agent_workflow check --final
.venv/bin/python -B -m scripts.workflow_ticket_pilot verify --reviewer critic/replay --feedback-id F-001
.venv/bin/python -B -m unittest discover -s tests -v
```

对新任务，Orchestrator 在 TASK.md 写入新的 Task ID、Run ID、输入提交与预算，然后运行 `agent_workflow init`。Planner 起草后，独立审查者给出包含 TASK.md 与 PLAN.md 指纹的证据，Orchestrator 用 `approve-plan` 登记。Executor 执行计划中的固定命令。Orchestrator 用 `open`、`transition` 路由反馈，复验通过后以 `accept` 登记最终证据。运行证据保存在 `results/workflow/<run-id>/`。[协议](AGENTS.md) · [试点结果](RESULT.md)

本次试点沿用原有独立工单仿真。各阶段的记录和验证数据可由上述命令复核。

## 项目结构

| 路径 | 内容 |
|---|---|
| [jamming/](jamming/) | 干扰信号生成模块及样式注册表 |
| [anti_jamming/](anti_jamming/) | 接收端处理、波形仿真及统一适配器 |
| [unified_framework.py](unified_framework.py) | 统一仿真框架，负责信号生成、模块加载和处理调度 |
| [configs/](configs/) | Phase 1 仿真配置 |
| [utils/](utils/) 和 [validate_evaluation.py](validate_evaluation.py) | 评测指标实现、离线评分表生成及输入校验 |
| [rl_framework/](rl_framework/) | PPO 策略网络、经验缓冲区和仿真环境 |
| [scripts/](scripts/) | 单步训练曲线、多步回放及归档评测入口 |
| [results/](results/) | 训练曲线、固定留出评测和实验配置 |
| [docs/](docs/) 和 [tests/](tests/) | 设计记录、实验报告与自动化测试 |

## 干扰样式

样式注册表列出 10 种干扰。大部分生成模块在 [jamming/](jamming/) 中，切片组合实现与切片处理代码放在同一文件中。Phase 1 离线评分表覆盖其中 7 个场景。[样式注册表](jamming/__init__.py) · [Phase 1 评测入口](validate_evaluation.py)

| 类型 | 名称 | 仿真用途 |
|---|---|---|
| 噪声压制 | [FMZuse](jamming/FMZuse.py) | 调频阻塞干扰场景 |
| 噪声压制 | [FMNoiseAimedJam](jamming/FMNoiseAimedJam.py) | 调频瞄准式干扰场景 |
| 噪声压制 | [FMNoiseSaopin](jamming/FMNoiseSaopin.py) | 扫频噪声干扰场景 |
| 噪声压制 | [AMNoiseGaiJam](jamming/AMNoiseGaiJam.py) | 调幅噪声干扰场景 |
| 噪声复合 | [NoiseProductJamming](jamming/NoiseProductJamming.py) | 乘积型噪声场景 |
| 噪声复合 | [NoiseConvolutionJamming](jamming/NoiseConvolutionJamming.py) | 卷积型噪声场景 |
| 频谱弥散 | [SMSP](jamming/SMSP.py) | 子脉冲频谱弥散场景 |
| 切片组合 | [SliceCombineJam](anti_jamming/qpzh.py) | 切片组合场景 |
| 欺骗干扰 | [RGPO](jamming/RGPO.py) | 距离门拖引场景 |
| 欺骗干扰 | [ISDJ](jamming/ISDJ.py) | 间歇采样转发场景 |

## 抗干扰算法

[适配器注册表](anti_jamming/adapters.py)将 8 类算法接入统一框架，其中频域对消有独立的校准适配项。Phase 1 的 21 个离散动作包含固定参数设置和不处理基线。

| 算法 | 类型 | 模块职责 |
|---|---|---|
| [WLN](anti_jamming/wln_filter.py) | 滤波 | 宽限窄滤波 |
| [FrequencyDomainCanceller](anti_jamming/FrequencyDomainCanceller.py) | 频域处理 | 频域对消及其校准变体 |
| [adapt_filter](anti_jamming/adapt_filter.py) | 自适应处理 | 子空间滤波研究基线 |
| [frft_filter](anti_jamming/frft_filter.py) | 域变换 | 分数阶傅里叶域滤波 |
| [FastSlowTimeProcessor](anti_jamming/FastSlowTimeProcessor.py) | 多维处理 | 快慢时间联合处理 |
| [Frequency_agile](anti_jamming/Frequency_agile.py) | 发射策略仿真 | 频率捷变 |
| [wave_agile](anti_jamming/wave_agile.py) | 发射策略仿真 | 波形捷变 |
| [qpzh](anti_jamming/qpzh.py) | 分段处理 | 切片重组 |

## 统一接口与仿真评测

1. [统一配置](configs/phase1_radar.py)和[仿真框架](unified_framework.py)生成目标与接收信号。每条样本由场景、强度档和仿真种子确定。
2. [离线评测](validate_evaluation.py)在同一输入上比较不同处理动作。评估记录包括 SINR 改善、检测结果、假峰、峰位误差和目标保真。[评分实现](utils/evaluation.py)
3. [数据加载与策略评测](scripts/evaluate_pairing_policies.py)按归档重建观测，读取选中动作的当步评分。Phase 1 奖励为 `SINR 改善（dB） + 2 × 检测成功指示值`。

| Phase 1 项目 | 设置 |
|---|---|
| 样本范围 | 7 个场景、4 个强度档，按仿真种子划分开发与留出 |
| 开发集 | 24 个种子，每种场景与强度组合都有覆盖，共 672 条样本 |
| 等权留出集 | 48 个独立种子，共 1,344 条样本 |
| 动作 | 21 个固定离散设置，含不处理基线 |
| CPPO 观测 | 一维 CNN 提取双通道信号特征，再拼接 7 维类别标签。两通道为归一化幅度和相位，形状为 `(2, 1024)` |
| Standard PPO 观测 | 7 维类别标签，经 MLP 提取特征 |

两个策略都直接使用仿真提供的类别标签。本实验衡量的是已知类别时的动作选择。干扰生成模块和接收端算法实现分别见 [jamming/](jamming/) 和 [anti_jamming/](anti_jamming/)，两种 PPO 模型共用 [PPOAgent](rl_framework/ppo_agent.py)。

## 强化学习与决策

Phase 1 的两条决策路径共用冻结的样本与评分。早期在线入口 [rl_framework/train.py](rl_framework/train.py) 使用 [AntiJamEnv](rl_framework/environment.py)，其接口和混合动作配置见 [强化学习框架说明](rl_framework/README.md)。

### 单步决策

每轮打乱并遍历 672 条开发样本，每条样本独立结束。策略为当前样本选一个动作，从冻结评分表取得奖励，整轮采样完毕后更新一次 PPO。历史基线使用 3 个训练种子，每次更新包含 3 个 epoch 和大小为 96 的小批次。

**500 轮对应每种模型、每个种子 336,000 个交互步和 500 次 PPO 更新。** 500 轮后的等权留出平均奖励为 CPPO **4.860**、Standard PPO **4.433**。[单步训练入口](scripts/trace_phase1_policy_training.py) · [500 轮报告](docs/reports/033_fix11_training_500_result.md)

### 多步决策

多步回放复用单步的观测、动作菜单和当步奖励。马尔可夫层分别推进场景类别和强度，六类状态映射到七个归档场景，回放入口再按当前场景和强度从归档取样。回合在末步结束，PPO 在回合内使用跨步回报。当前动作影响当步得分，场景与强度的后续转移由外生过程决定。完整工作区的回放入口为 `scripts/train_phase1_markov_replay.py`。[马尔可夫环境](rl_framework/discrete_markov.py)

| 比较项 | 单步 | 多步回放 |
|---|---|---|
| 样本顺序 | 每轮独立打乱 | 由马尔可夫转移组织为连续轨迹 |
| 回合边界 | 每步结束 | 回合末结束 |
| 留出评测 | 原等权留出集 | 同一批固定马尔可夫轨迹，同时报告原等权留出结果 |

已保存的多步短测收集了 **200 个交互步**，每回合 8 步，共 25 个回合，随后做了 **1 次 PPO 更新**。在 24 个固定留出回合的 192 步中，更新后平均奖励为 CPPO **1.287**、Standard PPO **0.601**。这份结果记录的是一次更新后的短测表现，和 500 轮单步基线的训练预算及留出分布不同。完整工作区的 `docs/reports/040_*` 报告记录了短测配置和回放审查。[200 步留出结果](results/phase1/task040_markov_replay/smoke.708nXy/evaluation/holdout_summary.csv)

复核配对命中时，先用开发集为每个场景确定与最高平均奖励相差 **不超过 0.05 分** 的动作集合，再统计留出轨迹的整体命中率和切换首步命中率。在同一批 192 步轨迹上，有逐步决策记录的单步 CPPO 经 24 轮训练后平均命中 **13.72%**，多步 200 步短测中的两种策略均为 **0%**。[近优命中结果](results/multistep_pairing_validation/near_optimal/by_position.csv)

### 独立工单对照

仓库另有一个独立的工单马尔可夫任务，用于在同一批轨迹上检查项目 PPO 实现及更新间隔。CPPO 和 Standard PPO 都比较每 8、16、32 步更新，每次拟合运行 600 回合。配置、结果和复现命令见 [训练说明](docs/decision_training.md)。

## 安装与复核

依赖为 NumPy、SciPy、PyTorch 和 Matplotlib。可选安装 TensorBoard 查看早期在线训练日志。

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

在包含 Phase 1 归档的工作区中，从仓库根目录运行以下命令复核单步和多步近优命中率。

```sh
python -B -m scripts.summarize_archived_pairing --output-dir "$(mktemp -d /tmp/phase1-hit-audit.XXXXXX)"
```
