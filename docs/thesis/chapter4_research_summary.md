# 第四章　不完整观测下的 GRU-CPPO 时序补偿

**核心结论。** 在 V4 的 15 个非零整帧缺测条件下，按全部决策位置统计，固定同一决策器后，V1 任务感知 GRU 相对零填充和上一有效帧分别增加 0.09937 和 0.05713 的每步奖励，五组种子方向一致。按种子计算，平均恢复了 50.68% 的损失。保留类别码时，零填充反而更好。V1 用于检验历史贡献，V3-D 是提前按验证集选定的综合性能候选，两者回答不同的问题。

> 最终证据来自 `task/chapter4-scheme-d-gru-cppo-v4` 的 `eca808c`。第三章基准为 `task/office-scheme-d-hybrid-v7` 的 `0438edf`。所有实验均为合成工单仿真，不能解释为真实雷达性能。

## 1　从单帧决策到历史补偿

第三章的联合模型从当前类别及其原型决定离散路由和连续预算。若两条输入都消失，单帧模型在不同类别下收到相同的空向量，不能据此区分当前状态。若只缺原型，类别仍可能足以支持路由。缺测率相同并不意味着决策丢失的信息相同。

方案 D 的驻留概率和下一个类别的方向偏好，使近期观测保留预测价值。但历史也会在状态切换后失效。研究假设限定为：**在当前信息不足且过程具有时序关联时，历史补偿能减少部分联合决策损失。** 主检验使用同一冻结决策器、相同轨迹上的配对差。另比较重新训练的决策器，以判断更高总奖励是否来自更强的补偿能力。

## 2　第三章与第四章环境一致性

|核验项|归档与复核结果|
|---|---|
|源码与转移|V7 的 18 个核心文件 SHA-256 与 V1～V4 一致。S1～S5 各含驻留阶段 1、2、3+，共 15 个状态，矩阵和初始向量一致|
|初始化与切换|仅第一阶段有初始质量，每类 0.2。阶段切换概率 0.05、0.05、0.65241；换类时以 0.90 概率转向循环下一类，其余三类平分 0.10|
|原观测|当前 $2\times64$ 原型经 CNN 输出 256 维特征，与五维类别码拼接。驻留阶段及需求不输入策略|
|动作与执行|五种路由和一个归一化预算。按动作 D0～D4 映射到 [2,22]、[2,18]、[2,20]、[5,44]、[2,12] 分钟|
|交互与奖励|每回合 16 步，原三角需求分布，完成项 0.7、有效进度 0.3、预留成本每分钟 0.015。动作和遮蔽均不改变状态演化|
|权重与复现|五个 V7 第 3000 回合检查点全部重载，权重和零遮蔽输出逐位核验。V1 只训练补偿模块，V3 的新模型另行标识|

![图4-1 环境与模型继承核验](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/stage4/figures/01_environment_model_consistency.png)

**图 4-1　继承关系能否复现。** [V7 核与指纹](../../results/workflow/office-scheme-d-hybrid-v7/environment_check.json) → [V1 环境核对](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/stage1/environment_check.json) → [V4 复核](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/environment/environment.json)。前两栏是转移矩阵及绝对差，最大差为 0。右栏为[原测试路径 90683 重放](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/stage1/v7_reproduction.csv)。每模型 16384 步，五个奖励依次为 0.693853、0.687812、0.701485、0.535043、0.691590，均值 0.661957 ± 0.071122，正确率 100%，完成率 94.35%。该组数据只核对继承关系。

## 3　遮蔽与历史窗口

记 $f_t$ 为原 CNN 特征，$e_t$ 为类别独热码，$m_t=1$ 表示缺测。[遮蔽函数](../../scripts/chapter4/missing.py)与[策略入口](../../scripts/chapter4/scheme_d_gru_cppo_v1.py)分别处理特征和类别码。

$$
\tilde f_t=(1-m_t)f_t,\qquad
\tilde e_t=
\begin{cases}
e_t,&\text{部分缺测},\\
(1-m_t)e_t,&\text{整帧缺测}.
\end{cases}\tag{4-1}
$$

完整观测是所有 $m_t=0$。部分缺测始终保留当前类别码；整帧缺测只在被遮蔽步同时丢失两路输入。随机模式按划分总步数无放回抽取固定配额。连续模式在回合内生成长度 1、2、4、8 的分离块，不跨回合。连续 1 步要求块间分开，与随机缺测不同。0% 单列，10%、30%、50% 各含随机和四种连续模式。

在缺测步 $t$，取本回合过去 8 步及一个当前空查询。令 $a_{tj}$ 表示位置 $j$ 在回合内、早于 $t$ 且可见；$g_{tj}$ 是距最近可见帧的步数截至 9 后除以 9，无可用帧或越界取 1。当前查询只向前查找。按 [`history` 和 `TicketGRU.forward`](../../scripts/chapter4/missing.py)，

$$
\begin{aligned}
a_{tj}&=\mathbf1\{0\le j<t,\ m_j=0\},\quad j=t-8,\ldots,t,\\
x_{tj}&=[a_{tj}f_j,\ \alpha a_{tj},\ \beta g_{tj}],\quad
u_t=\mathbf1\{\textstyle\sum_j a_{tj}>0\}.
\end{aligned}\tag{4-2}
$$

越界和遮蔽位置的特征块直接置零。**V1 实际采用 $\alpha=\beta=0$**，见[两种变体配置](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/stage1/config.json)。构造器保留两列，送入 GRU 前将其清零。可用历史标志 $u_t$ 仍控制回退。不能把这组结果归为显式时间间隔编码的贡献。

## 4　主方法：冻结 CPPO 的任务感知 GRU

![图4-2 V1补偿和旁路结构](figures/gru.png)

**图 4-2　历史信息从哪里进入决策。** 据 [V1 推理源码](../../scripts/chapter4/scheme_d_gru_cppo_v1.py)和[权重配置](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/stage3/selected_validation.csv)整理。补偿模块替代缺失的 CNN 特征，五维当前类别码仍受式（4-1）控制。没有缺测时直接走原网络。

记 $h_t$ 为 GRU 对本次九个输入的末隐藏向量，维度 32；$W,b$ 为 256 维线性读出参数。令 $F_t$ 表示送入决策器的特征。由[实际网络](../../scripts/chapter4/missing.py)及[原决策头](../../scripts/chapter4/scheme_d_gru_cppo_v1.py)，

$$
\begin{aligned}
h_t&=\operatorname{GRU}_{32}(x_{t,t-8:t})_{\rm last},\quad
\hat f_t=u_t(Wh_t+b),\\
F_t&=(1-m_t)f_t+m_t\hat f_t,\quad
(\pi_t,\mu_t,\sigma_t)=\operatorname{Actor}_{\rm frozen}([F_t,\tilde e_t]).
\end{aligned}\tag{4-3}
$$

窗口内没有有效帧时返回零特征。每次查询重新构造窗口，不把未来帧、缺测真值或别的回合的隐藏状态作为输入。评价用最大概率路由和高斯均值，经第三章原映射换算成合法预算。

设 $\mathcal M$ 为监督批内的缺测样本集，$d_t^\star$ 为该类正确动作。[拟合程序](../../scripts/chapter4/run.py)和[任务损失](../../scripts/chapter4/observation_objective.py)实际优化

$$
\begin{aligned}
L_{\rm rec}&=\frac{1}{256|\mathcal M|}\sum_{t\in\mathcal M}
\|\hat f_t-f_t\|_2^2,\\
L_{\rm task}&=-\frac{1}{|\mathcal M|}\sum_{t\in\mathcal M}
\log\pi_t(d_t^\star),\\
L_{\rm plain}&=L_{\rm rec},\qquad L_{\rm V1}=L_{\rm rec}+L_{\rm task}.
\end{aligned}\tag{4-4}
$$

真实特征和正确动作只用于监督、验证及离线计分。CNN、Actor、Critic 及归一化统计量冻结。梯度通过冻结的离散头传至补偿器，不更新 CPPO。任务项权重为 1，没有连续预算误差、连续概率或收益项。因此离散决策改善不保证连续参数改善。

## 5　关键实验与研究反馈

五组模型/路径为 42/1701 至 46/1705。各版测试路径分别为 140001、240001、340001、440001，不跨测试集相减。每版独立测试均为 191 回合，以五组掩码重复评价，不能视为 955 条独立轨迹。非零场景先各自按指定位置求均值，再等权平均 15 个场景；跨种子取均值与样本 SD。仅 V2、V3 的训练方式总表及 V4 预先选型计算两类等权均值。非零全位置含未遮蔽步；仅缺测子集不含这些步。

|研究问题|实验设计|实验结果|结果分析|研究反馈|
|---|---|---|---|---|
|4-E1　历史能否补偿|V1 固定同一 CPPO 比较六种输入|整帧时任务 GRU 高于零填充和上一帧|恢复特征与作对决策并不等价|检查冻结是否限制适应|
|4-E2　解冻是否有利|V2 同起点、同目标、同预算，只改可更新范围|30 次都选回第 0 批|不能把退化只归因于冻结|更换初值并拉长训练|
|4-E3　从零是否更好|V3 五种方式分别训练两类缺测|C 为从零组均值最高，A 波动最小，D 总均值最高|补偿器与决策器的影响混在一起|统一冻结、同模型消融|
|4-E4　优势在哪些条件成立|V4 新验证集锁定候选，新测试分层配对|整帧 V1 对两基线五组全胜，部分输给零填充|当前可见信息决定历史价值|保留条件化结论|

### 4-E1　提高状态恢复准确率是否必要

V1 每对使用 100 个训练、80 个验证回合。普通 GRU 共享于两种遮蔽；任务 GRU 分别训练。学习率 0.002、批量 256、最多 48 轮。训练至少 16 轮，耐心 8 轮，平台判据是相对改善 0.001，最终取最低验证目标。测试不参与选择。

![图4-3 GRU训练及验证损失](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/stage4/figures/02_gru_training_validation.png)

**图 4-3　监督训练何时停止。** [V1 逐轮日志](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/stage3/training.csv)，每条颜色代表一个种子，虚线为训练，实线为验证，点为选中轮。整帧任务模型选在第 34、31、20、29、48 轮。普通与任务模型目标不同，曲线高度不能直接排名。

|V1 原测试方法|部分全位置奖励|整帧全位置奖励|整帧仅缺测状态准确率|整帧仅缺测路由正确率|
|---|---:|---:|---:|---:|
|完整观测|0.66585|0.66585|100%|100%|
|零填充|0.67549|0.47018|20.42%|20.51%|
|上一有效帧|0.53744|0.51414|46.86%|46.85%|
|普通 GRU|0.59454|0.56854|66.20%|64.67%|
|任务 GRU|0.61059|0.57205|64.60%|66.64%|
|解析历史预测|0.57675|0.57508|68.99%|67.87%|

状态准确率用补偿向量与五个冻结 CNN 原型的均方距离最近者判别类别，不是 15 状态识别。完整观测行按相同掩码选取计分位置，仍读取真实当前输入。任务项使整帧缺测位置的路由正确率提高约 1.97 个百分点，最近原型准确率却下降约 1.60 个百分点。因此后续以实际动作和奖励为主。

[逐种子配对结果](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/stage4/paired_summary.csv)显示，整帧实际缺测位置上，任务 GRU 相对普通 GRU 的路由正确率在五组种子中均提高，连续独立收益平均增加 0.00292，却仅 1/5 为正。整帧全位置奖励平均增加 0.00352，只有 3/5 提高。解析参考利用已知转移矩阵和可见历史滤波，以后验加权原型，不读取隐藏类别。

### 4-E2　解冻范围能否解释退化

V2 从相同 V7 CPPO 和 V1 任务 GRU 出发，A 只更新 GRU，B 另更新离散头、连续均值与尺度头、Critic，保持 CNN 和 Actor 共享层冻结，C 全网更新。归一化运行统计量均不更新，C 可训练仿射参数。三组都使用分头 PPO，不延续式（4-4）的监督目标。每次新增 400 批，每批 256 步、3 个 epoch，共 102400 步。每 50 批验证一次，含初值，按非零全位置平均奖励选最高点，同分取早。

![图4-4 三种解冻范围的训练与验证奖励](../../results/workflow/chapter4-scheme-d-gru-cppo-v2/stage4/figures/02_training_validation_convergence.png)

**图 4-4　更新哪些参数能避免回落。** [V2 曲线记录](../../results/workflow/chapter4-scheme-d-gru-cppo-v2/stage4/curve_summary.csv)，采样回报为原有 25 批分窗，确定性验证另列，五种子均值 ± 样本 SD。30 次拟合的允许模块均有实际更新，但全部选回第 0 批。新测试上三组选中点均为 0.58985 ± 0.06014。未经重选的末轮 A、B、C 分别为 0.53270 ± 0.07946、0.53188 ± 0.06484、0.52708 ± 0.06698，最差分别为 0.39168、0.41809、0.40861。单纯解冻没有解决问题。目标改变、初始权重和采样方式均可能有关，本实验无法区分其因果作用。

### 4-E3　初始化与辅助约束

V3 复用 V2 训练与验证划分，每对 100 / 80 回合，重新从规定初值训练至 1200 批，每次 307200 步。A、B、C 对应随机参数一致。D 只继承第三章 CPPO，E 才继承两套权重。所有方案冻结归一化运行统计量，随机网络使用自身初始统计量。前 100 批每 10 批验证，以后每 50 批验证。下表来自 [V3 新测试](../../results/workflow/chapter4-scheme-d-gru-cppo-v3/stage4/summary.csv)，均为非零全位置，两类等权，独立收益使用选中点。

|方案|训练差异|选中奖励 ± SD|最差|末轮奖励|连续独立收益|
|---|---|---:|---:|---:|---:|
|A|随机起点，全网 PPO|0.57749 ± 0.01032|0.56425|0.56994|0.04053|
|B|随机起点，完整观测训 CPPO、冻结训 GRU、联合各 400 批|0.53913 ± 0.03279|0.49838|0.52094|0.02319|
|C|随机起点，全网 PPO 加特征 MSE|0.58620 ± 0.04560|0.52013|0.58233|0.04860|
|D|V7 CPPO 加随机 GRU，全网 PPO|0.60155 ± 0.02164|0.57352|0.59288|0.03836|
|E|V7 CPPO 加 V1 GRU，全网 PPO|0.58555 ± 0.05823|0.48144|0.54177|0.00708|

V3-C 的权重为 1 的重建项以当前 CNN 完整特征为目标，停止目标端梯度，**没有** V1 的离散负对数似然。每次新增 86400 个监督目标，三个 epoch 重复使用。D、E 各继承 48000 步 CPPO 训练，E 另含历史 GRU 监督成本，追加步数相同不等于总成本相同。

![图4-5 五组初始化与训练方式的验证曲线](../../results/workflow/chapter4-scheme-d-gru-cppo-v3/stage4/figures/10_validation.png)

**图 4-5　初值能否持续带来优势。** [V3 验证记录](../../results/workflow/chapter4-scheme-d-gru-cppo-v3/stage4/validation.csv)，横轴为新增交互千步，线为五种子验证均值，逐点 SD 见原表。E 十次均选初值。以验证奖励 0.55 为阈值，A、B、C 分别有 9、3、7 次达到；未达到记 NA。C 在达到阈值的从零组中分类型中位步数最少，A 的测试 SD 最小。C 相对 E 末轮高 0.04056，选中点却只高 0.00065。D 综合均值最高，但对固定 V1 仅 2/5 种子综合奖励提高，种子 45 提高 0.14442。不能据此断言从零训练全面胜出，也不能把 E 退化确定归因于预训练目标冲突。

### 4-E4　冻结统一测试与最终候选

[V4 验证记录](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/validation/verification.json)使用独立路径 430001、掩码 430002、80 回合。按非零场景全位置奖励、两类和五种子等权，D 为 0.588790、V1 为 0.585885、C 为 0.572428、A 为 0.562320。先锁定 D，再生成测试路径 440001 和掩码 450001。权重不再更新。下表按[同一测试](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/summary.csv)分列两类，正确率和完成率按“部分 / 整帧”排列。

|方法|部分奖励 ± SD|整帧奖励 ± SD|路由正确率|完成率|
|---|---:|---:|---:|---:|
|完整观测 V7|0.66686 ± 0.07586|0.66686 ± 0.07586|100 / 100%|94.14 / 94.14%|
|零填充|0.67724 ± 0.06091|0.46988 ± 0.05325|100 / 76.06%|92.92 / 71.26%|
|上一有效帧|0.53543 ± 0.06013|0.51212 ± 0.05928|86.11 / 83.42%|80.92 / 78.47%|
|普通 GRU|0.59161 ± 0.06700|0.56568 ± 0.06646|91.80 / 88.83%|86.38 / 83.68%|
|V1 任务 GRU|0.60718 ± 0.05867|0.56925 ± 0.06056|93.62 / 89.43%|88.56 / 84.62%|
|V3-A|0.59953 ± 0.01106|0.56376 ± 0.01288|87.14 / 82.43%|85.63 / 80.56%|
|V3-C|0.59532 ± 0.05679|0.58694 ± 0.03851|84.89 / 84.60%|82.86 / 82.81%|
|V3-D|0.67200 ± 0.01827|0.54028 ± 0.02972|95.90 / 81.21%|95.43 / 80.29%|
|解析预测|0.57484 ± 0.06754|0.57319 ± 0.06727|90.02 / 89.84%|84.79 / 84.62%|

V3-D 在部分和整帧两套模型下的 0% 缺测奖励分别为 0.70196、0.70440，对应非零缺测平均损失为 0.02996、0.16413。V1 共享 V7 的完整观测基准。V1 与 D 的整帧最差种子奖励分别为 0.46130、0.50341。D 在部分缺测均值高，整帧下降较多；C 在整帧全位置最高。上述测试差异不用于改选。解析参考整帧比 V1 高 0.00394，不能宣称 GRU 超越已知矩阵预测。

![图4-6 缺测率与奖励](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/figures/01_reward.png)

**图 4-6　缺测率升高时能挽回多少奖励。** [V4 逐种子数据](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/seed.csv)，每档非零率等权平均随机和四种连续条件。图 4-6～4-11 的误差线均为跨种子样本 SD。整帧缺测率 10%、30%、50% 下，V1 相对零填充依次提高 0.03555、0.09999、0.16256，相对上一帧提高 0.01808、0.05683、0.09646，均为 5/5 正向。相对优势扩大时，绝对奖励仍从 0.63629 降到 0.50005。

![图4-7 缺测率与策略正确率](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/figures/02_accuracy.png)

**图 4-7　部分缺测为何例外。** [V4 全位置正确率](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/summary.csv)，同图 4-6 口径。保留类别码时 V7 零填充仍全对，平均预算从 19.085 降至 17.894 分钟，成本下降抵消部分完成损失。V1 相对零填充低 0.07006，相对上一帧高 0.07175。历史可能与仍然可靠的当前信息冲突。

![图4-8 连续缺测长度与综合奖励](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/figures/03_burst.png)

**图 4-8　长缺口能否持续补偿。** [V4 连续分组](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/paired.csv)，各长度等权平均三档非零率。整帧连续 1、2、4、8 步，V1 对零填充分别增加 0.12006、0.09928、0.09958、0.07212，对上一帧增加 0.01632、0.03531、0.09243、0.10067。每种长度均五组全胜，但 8 步时自身奖励只剩 0.54314。相对上一帧的优势包含上一帧随间隔增长而过时的影响。

![图4-9 切换时刻的奖励与策略正确率](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/figures/04_switch.png)

**图 4-9　切换是否破坏历史价值。** [V4 切换分层](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/summary.csv)，只看切换且缺测的决策。下表补充整帧缺测的奖励分层，首步缺测纳入“仅缺测”，不归入持续或切换。V4 没有另存最近原型准确率，状态恢复分析仅引用 V1 对应测试，不以路由正确率替代。

|整帧方法|全位置|仅缺测|持续且缺测|切换且缺测|
|---|---:|---:|---:|---:|
|零填充|0.46988|0.01015|0.01110|0.01700|
|上一有效帧|0.51212|0.16038|0.35044|−0.26663|
|V1|0.56925|0.34812|0.43640|0.20018|
|V3-C|0.58694|0.33442|0.47457|0.03754|
|V3-D|0.54028|0.16165|0.23404|0.01424|
|解析预测|0.57319|0.36301|0.41670|0.30453|

V1 在切换缺测时相对零填充和上一帧均五组改善，但正确率仅 51.46%。C 在全位置领先，实际缺测步却低于 V1。评价补偿不能只看大量可见步带来的收益。

## 6　把历史、决策器和连续参数的作用分开

![图4-10 同模型移除历史](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/figures/05_history.png)

**图 4-10　正常历史比空历史多带来多少奖励。** [V4 消融实现](../../scripts/chapter4/scheme_d_gru_cppo_v4.py)，正常减空历史，分别统计全部和缺测位置。保持当前可见信息与权重不变。空窗口触发式（4-3）的回退，动作与自身零填充逐项一致。这是输入分布改变下的辅助诊断，不能把它与零填充当作两份独立因果证据。

对同一冻结模型，令 $R_M$ 为方法 $M$ 在相同样本的平均奖励，$R_M^0$ 为保留该方法路由、换成该路由默认预算的奖励，$G_M$ 为连续独立收益。令 $H,Z,F$ 分别表示正常历史、零填充和自身完整观测。[配对汇总代码](../../scripts/chapter4/analyze_scheme_d_gru_cppo_v4.py)采用

$$
G_M=R_M-R_M^0,\qquad
R_H-R_Z=(R_H^0-R_Z^0)+(G_H-G_Z).\tag{4-5}
$$

|同模型全位置对照|正常减零填充|固定预算路由贡献|连续贡献变化|正常减上一帧|
|---|---:|---:|---:|---:|
|部分 V1|−0.07006|−0.05641|−0.01365|+0.07175|
|整帧 V1|+0.09937|+0.10113|−0.00176|+0.05713|
|部分 D|−0.02089|−0.01441|−0.00648|+0.11008|
|整帧 D|+0.04033|+0.04097|−0.00065|−0.00297|

整帧 V1 路由正确率相对零填充提高 13.37 个百分点，连续分量未同步提高。D 对原 V7 零填充的 +0.07039，约 +0.03007 来自同为零填充时决策网络的差别，另外 +0.04033 来自 D 内部历史对照。D 比 V7 上一帧高 0.02815，却略低于自身上一帧。分项因四舍五入可能差一个末位。

![图4-11 同模型奖励恢复率与种子差异](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/figures/06_recovery.png)

**图 4-11　恢复了多少原有能力。** [V4 逐种子和汇总](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/summary.csv)。先按种子 $s$ 汇总非零场景。自身完整观测的损失 $L_s$ 与恢复率 $\eta_s$ 按[实际分母判据](../../scripts/chapter4/analyze_scheme_d_gru_cppo_v4.py)计算。

$$
L_s=R_{F,s}-R_{H,s},\qquad
\eta_s=\frac{R_{H,s}-R_{Z,s}}{R_{F,s}-R_{Z,s}},
\quad R_{F,s}>R_{Z,s}.\tag{4-6}
$$

非正分母记不适用，不填零、不截断。整帧 V1 从完整观测 0.66686 降至零填充 0.46988，补偿后 0.56925，仍损失 0.09761。五个有效种子的平均恢复率为 50.68%，用组均值作比为 50.45%。整帧普通 GRU、A、C、D、解析参考的逐种子平均分别为 48.51%、21.38%、42.66%、19.80%、52.33%。部分缺测 V1 全组分母为负，仅 1/5 种子有效；D 仅 2/5 有效，小分母使比例不稳，宜读绝对差。

## 7　结论与适用范围

V1 在固定 V7 决策器下给出了整帧补偿的直接证据，包括持续、切换和连续缺测情形。它主要恢复离散策略，未完全恢复完整观测奖励，也未证明连续参数普遍改善。部分缺测若已有充分当前线索，补偿可能降低收益。V3 表明重建约束和部分预训练有助于部分指标，但跨种子稳定性、连续收益和整体均值对应不同方案。保留验证选定的 D 评价综合性能，不据新测试更换候选。

五个种子共用同一测试银行。5/5 仅说明方向一致，不代表已证统计显著。固定类别原型、已知转移规律和有限历史窗口限制外推。特别是切换时刻，历史可能已经失效。

## 附录　实验索引与复核入口

|实验编号|研究问题|实验版本|提交版本|原始数据|图表|主要结论|
|---|---|---|---|---|---|---|
|4-E1|同模型历史是否有效|V1|`67025a5`|[传统方法](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/stage2/metrics.csv) · [GRU 与解析](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/stage3/metrics.csv)|图 4-1～4-3|整帧路由改善，状态恢复不等价|
|4-E2|冻结是否受限|V2|`3ff6065`|[选中点](../../results/workflow/chapter4-scheme-d-gru-cppo-v2/stage3/metrics.csv) · [末轮](../../results/workflow/chapter4-scheme-d-gru-cppo-v2/stage3/terminal_diagnostic/metrics.csv)|图 4-4|解冻未阻止回落|
|4-E3|从零与继承|V3|`daa3a2d`|[训练权重与日志](../../results/workflow/chapter4-scheme-d-gru-cppo-v3/stage2/fits) · [独立测试](../../results/workflow/chapter4-scheme-d-gru-cppo-v3/stage3)|图 4-5|性能与稳定性需分开|
|4-E4|哪些条件稳定|V4|`eca808c`|[验证](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/validation/metrics.csv) · [逐种子测试](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/test) · [配对](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/analysis/paired.csv)|图 4-6～4-11|V1 解释历史，D 为正式候选|

- 最终环境为 [V7 方案 D](../../results/workflow/office-scheme-d-hybrid-v7/environment_check.json) 加[原遮蔽机制](../../scripts/chapter4/missing.py)。[V7 权重清单](../../results/workflow/office-scheme-d-hybrid-v7/model_fingerprints.json)与 [V1 权重目录](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/stage3/weights)分别保留基础决策器和补偿器。正式 D 见 [V3 拟合目录](../../results/workflow/chapter4-scheme-d-gru-cppo-v3/stage2/fits)内 `seed-{42…46}/{partial,complete}/D/selected.pt`。以 [V4 张量指纹](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/environment/models.json)核对。
- 运行与配置：[V1](../../scripts/chapter4/scheme_d_gru_cppo_v1.py) / [配置](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/stage1/config.json) · [V2](../../scripts/chapter4/scheme_d_gru_cppo_v2.py) / [配置](../../results/workflow/chapter4-scheme-d-gru-cppo-v2/stage1/config.json) · [V3](../../scripts/chapter4/scheme_d_gru_cppo_v3.py) / [配置](../../results/workflow/chapter4-scheme-d-gru-cppo-v3/stage1/config.json) · [V4](../../scripts/chapter4/scheme_d_gru_cppo_v4.py) / [选型锁定](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/test/selection.json) / [复核](../../scripts/chapter4/verify_scheme_d_gru_cppo_v4.py)。
- 科学程序验收：[V1](../../results/workflow/chapter4-scheme-d-gru-cppo-v1/scientific_acceptance.json) · [V2](../../results/workflow/chapter4-scheme-d-gru-cppo-v2/scientific_acceptance.json) · [V3](../../results/workflow/chapter4-scheme-d-gru-cppo-v3/scientific_acceptance.json) · [V4](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/scientific_acceptance.json)。各版四阶段均 PASS。单 Agent 程序复核不等于独立多角色签审。V4 独立解析重放曾有一处连续参数相差一个浮点刻度，[复核日志](../../results/workflow/chapter4-scheme-d-gru-cppo-v4/logs/replay.log)保留该记录，原路径精确重放，动作与完成判定未变。
