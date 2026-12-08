# 工单方案 C 完整观测复跑方案

- Task ID `OFFICE-C-1000`，Run ID `office-c-1000-001`，Input version `1e9364af24ac9c0a1e8b69754077815fcb8e5fbb`。
- 先经独立评审绑定 TASK 与 PLAN 指纹，再执行烟测与一次正式运行。墙钟预算 1800 秒，最多返工 3 次。

## 冻结场景与分割

直接复用 `scripts/office_markov_dynamics.py` 的 `flow_paths("capped_age", ...)` 与 `track_fields`。每回合独立抽取均匀首类，年龄从 1 开始，延续时封顶于 3，三档切换概率依次为 1/6、1/4、5/12，切换时均匀抽取其余四类并重置年龄。派单动作不改变工单流。保持原源码、转移和历史归档，登记使用的源文件指纹。

沿用 `scripts/benchmark_ticket_routing.py` 中的五类、五部门、顺序及正确映射。正确部门奖励为 1，其余为 0。使用 `results/decision_training/office_600ep/run_project_models.py` 的 `observation_prototypes`、`make_agent` 与归档算法设置。Standard PPO 输入为当前类别的五维 one-hot，CPPO 同时输入当前类别确定的两通道 64 点原型。这里的完整观测指当前工单类别与其原型表征。年龄、位置和历史用于生成与分层。

各策略共同使用原封存留出文件。来源为 `results/workflow/office-markov-001/<阶段>/tracks/capped_age--holdout-<种子>.npz`。将源文件原字节复制到本次归档，核对源文件和副本均匹配下列 SHA-256；按行复核数组字段 `category`、`age`、`switched`、`terminal`。

| 阶段 | 留出种子 | 回合 | 首步 / 持续 / 切换 | SHA-256 |
| --- | --- | --- | --- | --- |
| formal | 9101 | 64 | 64 / 667 / 293 | `7e5e3eb0c7d43bd88285cfbc7e1849daead4e8b13797ec17f610a2113799169d` |
| formal | 9102 | 64 | 64 / 687 / 273 | `9c2d8ff888d4265de4fc0734afd2f821e95677ee35a36afb8437673c8bd03089` |
| formal | 9103 | 64 | 64 / 688 / 272 | `3e1656705e2044516bdf4ec98bf074bddddda048767ed73a0266d79611ecfed5` |
| smoke | 19101 | 16 | 16 / 172 / 68 | `83a3134916b5cdd178ef33de2218eb7ce4cf823afb4e1fe58db6b75e9d94581f` |

## 固定训练与对照

- 三个正式配对 `(初始化种子, 训练路径种子)` 为 `(42,1701)`、`(43,1702)`、`(44,1703)`。每对的 CPPO 与 Standard PPO 共用训练轨迹 `default_rng([path_seed, episodes, 1])` 和逆累积分布抽样的 `float32` 均匀数 `default_rng([init_seed, path_seed, episodes, 2])`。每次拟合 1000 回合 × 16 步，每 8 步更新，CPU 单线程、minibatch 8、PPO 3 epochs。每次拟合 16000 个交互、2000 次 PPO 更新、6000 次 Adam 更新和 1000 个中点截断。
- 每回合第 8 步为非终止截断。沿用归档 `critic_at_cut`，在该次更新之前用第 9 步的原型及类别计算 `V`，仅在缓冲区最后一项对 PPO 目标加 `gamma × V`。逐步记录的实际奖励保持原 0/1。第 16 步为真终止，续值为 0。保存切点位置、终止标志、续值与缓冲区目标奖励，核验无跨回合续接。
- 烟测沿用 `(142,11701)` 和 16 个训练回合，每算法 32 次 PPO 更新、96 次 Adam 更新和 16 个中点截断。通过独立复算后，按两种烟测拟合耗时之和乘 `3 × 1000/16` 估算正式拟合时间，计入留档与复核时间后核对预算。
- 只用固定预算末端模型在留出集取概率最大部门。当前类别规则始终选正确部门。延迟一张工单规则在首步按当前类别，其余步按同回合上一张类别。独立检查前者全中，后者只在切换步失误。

## 验收与第四章复用

从原始类别、动作与终止位置独立复算真实奖励、每回合训练奖励、总训练奖励与每步平均训练奖励。终局留出结果按算法、拟合配对、留出种子及整体、首步、持续、切换分层记录命中数和分母。首步独立分层，其余按与同回合前一张类别是否相同划分。正式留出每次拟合分母为 3072、192、2042、838。每个拟合先合并三个留出库再计算比率。训练奖励率与留出指标均以各拟合的数值为样本，报告三个配对上的均值和样本标准差（`ddof=1`）。配对差按同一配对计算。固定规则一次汇总。

保存逐步轨迹、动作与奖励、更新日志、参数配置、依赖版本、种子、文件指纹，以及训练曲线、算法指标和种子对比图。保留三个完整观测 CPPO 末端 checkpoint、原型、类别与部门映射、固定留出轨迹及加载配置，供第四章工单复用。独立 Critic 在新实例中按配置重载末端权重，核对五类策略概率（`rtol=0, atol=1e-7`）、逐步贪婪动作与指标。烟测还须验证拒绝错误切点或跨回合切换的内存副本，正式复查更新数和 CPPO 投影层 Adam 步数。

## 复现命令

```sh
.venv/bin/python -B -m scripts.office_scheme_c_1000ep smoke --output-dir results/workflow/office-c-1000-001/smoke
.venv/bin/python -B -m scripts.verify_office_scheme_c_1000ep --stage smoke --input-dir results/workflow/office-c-1000-001/smoke --report results/workflow/office-c-1000-001/smoke-review.json
.venv/bin/python -B -m scripts.office_scheme_c_1000ep run --smoke-review results/workflow/office-c-1000-001/smoke-review.json --output-dir results/workflow/office-c-1000-001/formal
.venv/bin/python -B -m scripts.verify_office_scheme_c_1000ep --stage formal --input-dir results/workflow/office-c-1000-001/formal --report results/workflow/office-c-1000-001/formal-review.json
```
