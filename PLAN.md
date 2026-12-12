# CH4-D-GRU-CPPO-V2 固定研究方案

## 输入与方法的定义
父提交 `67025a5effd09e66312a78856a61b63bd1513bbd`。V1 全部原始档案保留；阶段1运行旧独立检验器只读复验。调用原 V7/V6 `v1.check_env/inputs/load_frozen/new_track` 和 V1 `missing.observe/history/masks_for/simulate/measure`。同一初始化为五份 V7 3000回合 CPPO + 对应 V1 部分或完整缺测任务感知 GRU。A0 不做新增更新；A/B/C 是公平追加训练组。A：仅 GRU；B：GRU、Actor 离散输出头、连续均值及尺度输出头、全部 Critic MLP（Actor.shared 冻结，按用户“决策头”范围）；C：GRU、CNN特征提取器、Actor全部和 Critic。所有模型保持 eval 模式，BatchNorm running_mean/running_var/num_batches_tracked 等缓冲区冻结；C 中 BatchNorm affine 是可训练参数。原结构、输入、动作、采样及评分不改。全部对照使用同一个新目标；不把 A0 的历史监督目标和新增训练混同。

## 训练目标和预先固定预算
- 新增统一采用 V7/V6 原有**分头 PPO 裁剪**（`v4.split_actor_loss`）、原奖励、原 GAE、价值裁剪 MSE、原离散熵系数和 0.5 梯度范数裁剪；保留历史 gamma=.99、lambda=.95、clip=.2、entropy=.01、value clip=.2。无新增奖励、无辅助 oracle 标签或连续监督，不用测试数据；联合训练通过实际 sampled return/advantage 给离散/连续/价值分支提供梯度。A 中冻结 Actor/Critic 的梯度仍可沿合法输入反传至 GRU，不更新冻结参数。
- 用原 GRU 窗口8/隐藏32；其学习率 .002，CPPO 主网络/离散头/Critic/特征/共享层 .0001、连续两头 .0003。只为许可参数建立 fresh Adam（不继承历史优化器动量）；3个 PPO epoch，每 rollout 256步（16个完整16步回合），同一 minibatch256，GAE 无跨回合，整回合末 bootstrap=0。每次 rollout 在当前策略新采样，同一外生轨迹、需求、mask 和公共随机均匀/高斯数（不同方法可有不同动作和回报，属 on-policy 而非数据偏差）。原 V1 48轮是旧监督训练上限，新预算单独锁定。每拟合 100个训练回合×16场景的银行完整走4遍，固定400个 rollout=102400交互，1200 Adam step。30次拟合，共3,072,000个交互及36,000个梯度步，不早停/搜索；诊断只做首批 forward/backward 小测而不 step。每50 rollout验证一次（0,50,…400），选独立验证15个非零条件等权全步奖励最大点，平局最早，允许0点；保留最终和选中权重、验证逐步记录、训练实际奖励、参数与 buffer hash、每次梯度范数及最终/选中 L2 参数变化。原历史上限48轮未增加结构搜索。
- 训练银行每对100回合：路径种子 `220000+path` 用原 V6 训练轨迹生成；验证80回合 `230000+path` 用原 V6 评价银行。掩码根 `[seed,3042,场景索引]` 与V1相同方式；公共 schedule 与动作随机源 `[seed,path,260001]`，每遍所有(场景,回合)的独立固定排列，每16回合一批，三组/两观测共享。独立于V1全部 RNG。观察只根据 V1 已遮蔽输入；为了使 C 可微，使用原 history 对合法可见类别编码构建历史，再沿真实 CNN 表征做可微 gather/矩阵乘，原始 W+1 输入、mask/gap、无有效历史零输出与 V1 逐元素核对。不让监督真值或需求进入 forward。
- 新测试在所有模型选择锁定后生成：固定路径 `240001`、掩码根 `250001`，191个独立回合、5份掩码安排，沿用V1的完整组合16缺测条件及两种观察；所有方法与五种子共用。保留全观测、零填充、上一有效帧、普通GRU、解析历史预测、V1任务感知 A0 及新增A/B/C 共9方法。完整观测与未遮蔽位置旁路GRU，但更新后 CPPO 可与V7不同。旧V7 1024×16完整留出仅用于阶段3能力保持补充，绝不用于训练/选择。禁止跨划分状态+需求事件重复，允许自然类别序列重复，不改转移规律。
- 主要评价：15个非零场景先各自等权、每种子后平均；部分/完整分别以及二者等权作为总体对比，不按测试动态择权。全部/缺测/切换缺测/其余原V1分层分别计分。连续独立收益沿用原 V1 同一所选部门+需求的默认预算反事实，理论最优差距沿用原 V1 给定类别的期望理论值，分钟差只在正确路由子集。五种子配对 A−A0、B−A、C−A、C−B 的均值、样本SD、最差、正向种子数；不删难种子45。
- 训练稳定性：真实 sampled reward 的25-rollout窗口曲线，验证为确定性奖励；收敛速度定义为首次达到从初值至最佳值95%改进的固定验证点（无改善记0）；中期0..200及后期200..400的验证峰谷最大回落、最终相对最佳回落、训练平滑回落、种子间奖励SD与最差、计算耗时和训练参数量。稳定性从上述多个指标和问题选择回答，不能只按最高奖励。选中与最终若不更新某模块或选0，分别如实报告；不以收益为科学门禁。

## 阶段命令和验收门禁
在 V2 工作树根用原 `.venv`（或原仓库 `.venv/bin/python` 绝对路径）。`r=results/workflow/chapter4-scheme-d-gru-cppo-v2`；每阶段生成后运行分离校验程序，无 PASS 不进入下一阶段。预算3600 s、累计最多3次返工；只允许既定规模，不以测试调整训练。V1 只读原四阶段重放已保存 `v1_replay.json`，正式阶段1核对它和新接口。

1. `.venv/bin/python -B -m scripts.chapter4.scheme_d_gru_cppo_v2 phase1 "$r"`；`.venv/bin/python -B -m scripts.chapter4.verify_scheme_d_gru_cppo_v2 1 "$r"`：锁定旧证据、18源文件、V7/V1模型、原输入 forward等价、因果接口及初始组指纹。
2. `...scheme_d_gru_cppo_v2 phase2 "$r"`；`...verify_scheme_d_gru_cppo_v2 2 "$r"`：11条独立路径中的10个拟合路径、mask/公共schedule复算、30拟合的采样及梯度/实际更新、冻结和buffer、1200步、验证原始评分及可重载的选中/终点。
3. `...scheme_d_gru_cppo_v2 phase3 "$r"`；`...verify_scheme_d_gru_cppo_v2 3 "$r"`：全新第11条测试路径在训练锁定后生成，全部9方法逐条件重放和独立计分，旧V7完整能力保持。
4. `.venv/bin/python -B -m scripts.chapter4.analyze_scheme_d_gru_cppo_v2 "$r"`；`...verify_scheme_d_gru_cppo_v2 4 "$r"`：独立重算条件/配对/稳定性与真实八张PNG/PDF图，记录科学验收。运行本任务回归测试与适用V1/V7只读回归，归档结果。

单 Agent 使用分离程序验收，证据绑定 TASK/PLAN、输入提交、产物与代码指纹。既有 native-agent 工作流门禁不允许虚构审查身份，单独如实登记。科学验收仅检查实验协议及数据，不以预期领先为PASS条件。分支从用户指定父commit创建，Git发布使用已恢复的原有本地代理，不覆盖当前检出/其它分支、不合并。
