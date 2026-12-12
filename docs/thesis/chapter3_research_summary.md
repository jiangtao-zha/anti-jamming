# 第三章　完整观测下的离散策略与连续参数联合决策

**研究结论。** 在方案 D 合成任务中，当两种算法都能正确选择离散策略时，连续参数仍有独立的决策价值。五种子配对测试中，CPPO 相对原默认参数的每步奖励平均增加 0.01751，完成率提高 14.19 个百分点。提高固定预算 5% 后，平均奖励排序反转。联合学习的价值取决于参数先验质量及学习稳定性。

> 版本基准为 `task/office-scheme-d-hybrid-v7` 的 `0438edf`。本章以合成工单的路由和时间预算为例，沿用 S1～S5 表示类别。所有结果仅适用于这一合成环境。数据来自归档，不新增训练。

## 1　研究问题与判据

离散策略解决“交给谁”，连续参数决定“分配多少”。正确选择处理部门只是完成任务的必要条件。若预算不足，任务可能只能部分完成；若为追求完成率而一律给足预算，多余的预留时间也会计入成本。即使策略正确率已达 100%，奖励仍有改进空间。

本章检验两个假设。第一，学习类别相关预算能否在路由不变时提高平均净奖励。第二，若固定预算已带有合理分布先验，学习带来的改进能否跨初始化、训练时长与先验偏差保持。主指标为同一留出集上的配对每步奖励差，用正确率、完成率、同策略预算收益和理论差距解释来源。以样本标准差和最差种子揭示均值掩盖的风险。全部“胜出”均为描述性比较。

## 2　方案 D 的状态、观测与动作

每回合 16 步，组合状态 $X_t=(i,a)$ 包含类别 $i\in\{1,\ldots,5\}$ 和截顶驻留阶段 $a\in\{1,2,3\}$，第三阶段表示已连续出现至少三步。共 15 个状态。记 $i\oplus k$ 为从 $i$ 循环向前移动 $k$ 类，条件切换概率 $h=(0.05,0.05,0.65241)$。初始分布和转移矩阵的全部非零项如下。

$$
\begin{aligned}
P(X_1=(i,1))&=1/5,\\
P_{(i,a),(i,\min(a+1,3))}&=1-h_a,\\
P_{(i,a),(i\oplus1,1)}&=0.9h_a,\\
P_{(i,a),(i\oplus k,1)}&=0.1h_a/3,\quad k=2,3,4 .
\end{aligned}\tag{3-1}
$$

[转移核源码](../../scripts/chapter4/office_dynamics_de.py)中的 `kernel("D")` 在切换时把驻留阶段重置为 1。第三阶段允许继续驻留，持续时间没有三步上限；动作不反馈到下一状态。每回合从第一阶段重新抽样，初始分布不同于平稳分布。

![图3-1 方案D的15状态转移矩阵](figures/scheme_d.png)

**图 3-1　驻留阶段如何改变切换概率。** 按 [V7 实际矩阵](../../results/workflow/office-scheme-d-hybrid-v7/environment_check.json)绘制，行是当前状态，列是下一状态，空白为零，标注取近似值。进入第三阶段后，转向下一类的概率从 0.045 增为约 0.5872。这是下一章历史信息可能有用的环境依据。

完整观测指原有输入均可用。策略能获得当前类别码，CPPO 还读取该类固定的 $2\times64$ 原型。驻留阶段、当步实际需求和未来状态不作为网络输入。原型由类别确定，因此两种输入并非相互独立的信息源。离散动作 $d$ 选择五个部门之一，以下按源码下标 0～4 记为 D0～D4。给定类别，需求 $Q$ 从三角分布生成，表中依次列下限、众数、上限。所有时间量均为分钟。

|状态|正确动作|需求分布|该动作合法预算|默认值|理论最优|
|---|---|---|---|---:|---:|
|S1|D1|(5,8,14)|[2,18]|10.71|13.43|
|S2|D4|(3,5,9)|[2,12]|6.81|8.74|
|S3|D0|(6,10,18)|[2,22]|13.62|16.98|
|S4|D3|(12,20,36)|[5,44]|27.24|31.99|
|S5|D2|(4,8,16)|[2,20]|11.62|14.99|

来源为[路由映射](../../scripts/benchmark_ticket_routing.py)、[资源参数](../../scripts/office_hybrid_resources.py)和 [V7 先验表](../../results/workflow/office-scheme-d-hybrid-v7/prior_parameters.csv)。默认值是对应类别需求的第 80 百分位。合法区间由**实际选择的动作**决定，表中列出正确选择时的对应关系。

令 $I=\mathbf1\{d=d_i^\star\}$，$b$ 为实际预算，错派不产生有效进度，但仍支付预留成本。[原评分函数](../../scripts/office_hybrid_resources.py)给出的每步奖励为

$$
r(i,Q,d,b)=0.7I\mathbf1\{b\ge Q\}
 +0.3I\min(1,b/Q)-0.015b.\tag{3-2}
$$

给定正确动作，记 $F_i,f_i$ 为需求的分布函数和密度，$H_i(b)=\int_b^\infty f_i(q)/q\,dq$。对式（3-2）取条件期望，可得到[理论预算求解器](../../scripts/office_hybrid_optimum.py)实际使用的目标与边际收益。

$$
\begin{aligned}
J_i(b)&=F_i(b)+0.3bH_i(b)-0.015b,\\
J_i'(b)&=0.7f_i(b)+0.3H_i(b)-0.015,\\
b_i^\star&\in\arg\max_{b\in[L_{d_i^\star},U_{d_i^\star}]} J_i(b).
\end{aligned}\tag{3-3}
$$

求解器比较合法端点、截入区间的众数和需求上界。当众数至需求上界内的导数由正变负时，再以 55 次二分求根，并检查错误路由不能更优。该参考已知类别和需求分布，无法预知本步需求。类别等权的最优期望奖励为 0.7314，V7 留出集实现值为 0.7303。后文测试差距使用后者。有限样本实现值不构成逐样本上界。

## 3　从固定预算到联合策略

![图3-2 两种网络的输入与动作输出](figures/actors.png)

**图 3-2　哪些模块参与预算决策。** 据 [V2 构造器](../../scripts/office_scheme_d_hybrid_v2.py)、[网络定义](../../rl_framework/ppo_agent.py)及 [V7 检查点](../../results/workflow/office-scheme-d-hybrid-v7/model_fingerprints.json)的张量形状整理。Standard PPO 以 5 维类别码经 ReLU 多层感知机提取 256 维特征。CPPO 经三层一维卷积（通道 32/64/128，核宽 7/5/3，步长 2，批归一化及 ReLU）投影到 256 维，再拼接类别码形成 261 维输入。Actor 与 Critic 分别使用两层 128 单元 tanh 网络。两组编码器不同，直接奖励差不能全部归给连续头。

两个 Actor 都输出五类分布。Standard PPO 执行该动作的默认预算。CPPO 另输出一个标量均值和对数标准差，与离散头共享隐藏表示。训练时采样潜变量 $z$，评价时取离散最大概率动作和 $z=\mu$。根据[动作变换](../../scripts/audit_chapter3_synthetic_actions.py)及[预算执行](../../scripts/office_hybrid_resources.py)，

$$
z\sim\mathcal N(\mu,\sigma^2),\quad
\sigma=\exp(\operatorname{clip}(\ell,-3,0.5)),\quad
b=L_d+(U_d-L_d)\frac{1+\tanh z}{2}.\tag{3-4}
$$

这里 $\ell$ 为尺度头原始输出。高斯头给出通用归一化位置，动作决定分钟区间。训练保留采样潜变量，固定同一动作和变换后，概率比中的雅可比因子相消。令 $p,g$ 分别为离散概率与潜变量高斯密度，新旧策略在同一样本上比较，$\widehat A$ 为标准化 GAE 优势。

$$
\begin{aligned}
\rho_d&=p_\theta(d\mid o)/p_{\rm old}(d\mid o),\quad
\rho_z=g_\theta(z\mid o)/g_{\rm old}(z\mid o),\\
L(\rho)&=-\operatorname{mean}\min\big(\rho\widehat A,
\operatorname{clip}(\rho,0.8,1.2)\widehat A\big).
\end{aligned}\tag{3-5}
$$

[原裁剪实现](../../scripts/train_synthetic_office_ppo.py)中 Standard PPO 取 $L(\rho_d)$，V2 联合策略取 $L(\rho_d\rho_z)$。自 [V4 分头实验](../../scripts/office_scheme_d_hybrid_v4.py)起分别裁剪、共用优势，[V5 最终组合](../../scripts/office_scheme_d_hybrid_v5.py)的总损失为

$$
\begin{aligned}
V_c&=V_{\rm old}+\operatorname{clip}(V-V_{\rm old},-0.2,0.2),\\
L_V&=\max\{\operatorname{mean}[(V-G)^2],\operatorname{mean}[(V_c-G)^2]\},\\
L_{\rm total}&=L(\rho_d)+L(\rho_z)-0.01\operatorname{mean}\mathcal H(p_\theta)+0.5L_V .
\end{aligned}\tag{3-6}
$$

$G$ 是未标准化优势加旧价值，$\mathcal H$ 仅为离散熵。代码先对两项平方误差分别求均值再取较大者。Standard PPO 的价值与熵项相同，仅有离散裁剪项。最终训练用 Adam，主网和 Standard PPO 学习率均为 0.0001，连续均值及尺度头为 0.0003。两组均每 8 步更新，小批量 8、3 个 epoch，折扣 0.99、GAE 衰减 0.95、梯度范数上限 0.5。16 步回合中间的截断使用价值引导，终点不跨回合。每个 3000 回合模型对应 48000 步、6000 次 PPO 更新、18000 次 Adam 更新。详见 [V6 训练实现](../../scripts/office_scheme_d_hybrid_v6.py)和[原始收据](../../results/workflow/office-scheme-d-hybrid-v6/training_receipt.json)。

### 如何隔离连续参数收益

在同一状态和需求下，令 $R(d,b)$ 表示各步评分的均值，$d_C,b_C$ 是 CPPO 输出，$d_S$ 是 Standard PPO 路由，$b_0(d)$ 是指定先验下该动作的固定预算。[V7 配对评价](../../scripts/office_scheme_d_hybrid_v7.py)通过只替换预算构造中间对照。

$$
\begin{aligned}
\Delta_b&=R(d_C,b_C)-R(d_C,b_0(d_C)),\\
\Delta_d&=R(d_C,b_0(d_C))-R(d_S,b_0(d_S)),\\
\Delta_{\rm total}&=\Delta_b+\Delta_d .
\end{aligned}\tag{3-7}
$$

$\Delta_b$ 是同策略连续独立收益，$\Delta_d$ 是固定预算下的策略贡献。这是对已实现奖励的分解，不能据此单独识别编码器或某项训练技巧的因果作用。

## 4　五项实验如何逐步检验假设

早期三对种子为 42/1701、43/1702、44/1703，前者是初始化种子，后者是外生轨迹种子。扩展实验保留这三对并增加 45/1704、46/1705。同一实验内各组复用状态及需求，训练采样奖励、固定监测、独立验证和确定性测试分别报告。下表每行给出问题、控制、证据、解释及下一步选择。

|研究问题|实验设计|实验结果|结果分析|研究反馈|
|---|---|---|---|---|
|3-E1　联合输出是否有用|先扫描连续参数，再对三种网络做同轨迹 3000 回合配对|旧接口扫描奖励不变；接入预算后，联合组 0.6165，Standard 0.6507|接口有效不保证学习有收益|保留同策略预算反事实|
|3-E2　问题来自哪一头|检查三组终点和五组固定监测轨迹|路由全对时仍发生 0.1590 的监测奖励回落|连续预算是该段直接损失来源|分开检查两头的学习与裁剪|
|3-E3　怎样调整优化|单变量验证后再检验组合|组合验证均值 0.6948，最差 0.6883|平均和最差均超过单项|锁定双学习率和分头裁剪|
|3-E4　改进能否泛化|扩至五对种子，以同一新测试比较两个终点|3000 至 6000 回合的平均差由正转负|更长训练未消除退化|冻结 3000 回合组，另取留出集|
|3-E5　固定先验越好是否仍领先|五档先验仅替换分钟预算|+5% 时 CPPO 均值已落后|优势取决于先验和尾部风险|保留全部模型，限定结论|

### 3-E1　从可执行性到收益

[原始审查](../../results/workflow/office-d-hybrid-action-001/audit/parameter_scan.csv)对 25 类状态动作组合各扫描 21 点，奖励最大变化为零。旧任务没有预算执行接口。后续独立合成验证和 V2 才把预算接入资源消耗、完成判定与奖励。V2 再以 25×41 点确认执行链路。旧接口结果仅用于说明建模缺口，不能与新奖励直接比较。

V2 在 90619 的 191 条留出轨迹上，三种子联合 CPPO 为 0.6165 ± 0.0692，完成率 87.28%；固定 Standard PPO 为 0.6507 ± 0，完成率 80.30%。两者路由全对。纯离散 CPPO 为 0.3965 ± 0.2328，正确率仅 67.62%，说明只换编码器也可能改变路由表现。联合组相对默认的预算收益按种子依次为 −0.0863、−0.0607、+0.0444。只展示种子 44 会反转结论。

### 3-E2　路由收敛与预算退化

![图3-3 训练采样奖励](../../results/workflow/office-scheme-d-hybrid-v7/figures/01_training_reward.png)

**图 3-3　何时学会路由。** [V7 归档的 V6 采样记录](../../results/workflow/office-scheme-d-hybrid-v7/historical_training.csv)，每 50 回合原始分窗、五种子均值及样本标准差。曲线衡量带探索的训练回报。另查[确定性监测](../../results/workflow/office-scheme-d-hybrid-v6/evaluation/monitor_curves.csv)，每 50 回合首次观测到 100% 路由正确率的回合数，CPPO 依次为 50、200、50、400、100，Standard 为 850、300、300、1450、800。中位数分别为 100、800；首次达到不代表此后一直保持。

![图3-4 五种子预算收益监测](figures/monitor_gain.png)

**图 3-4　路由全对后奖励为何仍回落。** 据 [V6 监测原值](../../results/workflow/office-scheme-d-hybrid-v6/evaluation/monitor_curves.csv)逐种子绘制，无额外平滑。固定监测集 90659 共 4096 步。第 900 与 1500 回合路由均全对，确定性奖励由 0.67998 降至 0.52094，同策略预算贡献从 +0.03756 降至 −0.12148。同期采样奖励由 0.5927 降至 0.5384。两种曲线下降幅度不同；反事实能确定哪一项退化，不能确定具体优化原因。

### 3-E3　先验证单项，再验证组合

V4 从相同初值复用三组轨迹和随机流，验证集 90631 上的 V2 基准为 0.6183。提高连续头学习率得到 0.6449，分头裁剪 0.6416，探索尺度衰减 0.4843，冻结批归一化统计量 0.5174。按验证规则选学习率单项。原留出集三组得分为 0.69194、0.54590、0.68589，均值 0.6412，仍低于同集固定组。种子 43 对 S1 仅给出 3.92 分钟，低于最低需求 5 分钟。

V5 改用 90647 独立验证两项组合。学习率和分头裁剪单项分别为 0.6384、0.6350，组合达到 0.6948 ± 0.0070，最差 0.6883。再单独延长更新间隔、加入 KL 惩罚、衰减学习率、收紧梯度阈值，分别得 0.4507、0.6565、0.6129、0.6434，均未达到组合均值。组合在原 90619 测试上得 0.7019 ± 0.0074，配对收益 +0.0512。该测试集被多轮使用，三种子结果只支持进一步验证。

### 3-E4　五种子和训练时长

V6 复核原三对种子的训练前缀，再将五组训练延至 6000 回合。在独立测试 90671（512 回合）中，Standard 两个终点均为 0.64425。CPPO 由 0.66249 ± 0.07227 降至 0.63851 ± 0.06347，最差得分从 0.5335 升到 0.5529，但四组下降。种子 45 的 S2 预算仍只有 4.60 分钟，种子 46 对 S4 发生路由错误。末轮预算贡献仍有 +0.0188，正确率降至 96%，整体差为 −0.0057。继续训练无法同时保证两头稳定。

### 3-E5　固定先验敏感性与最终留出

V7 不训练。冻结 V6 原 3000 回合权重，使用新路径 90683 的 1024 回合、16384 步。将默认**分钟数**乘预定倍率后回映射，25 个组合均合法。两算法五组路由都 100% 正确，因而式（3-7）的路由项为零。Standard 五种子动作一致，种子间标准差为零，并不说明没有轨迹不确定性。

|预算相对默认|固定组每步奖励|固定组完成率|CPPO 减固定组|CPPO 胜出|
|---|---:|---:|---:|---:|
|−10%|0.56017|66.17%|+0.1018|4/5|
|−5%|0.60857|73.98%|+0.0534|4/5|
|原值|0.64445|80.16%|+0.0175|4/5|
|+5%|0.67576|85.82%|−0.0138|4/5|
|+10%|0.70060|90.66%|−0.0386|1/5|

![图3-5 学习预算与理论预算](figures/minutes.png)

**图 3-5　预算是否更接近最优。** 按 [V7 的 25 条参数记录](../../results/workflow/office-scheme-d-hybrid-v7/learned_parameters.csv)绘制，蓝点为五组，菱形为均值，误差线为样本标准差。对种子及类别等权，学习预算到理论最优的平均绝对误差为 3.350 分钟，默认值为 3.227 分钟。奖励曲线非线性，分钟误差并未同步改善。

![图3-6 多种子配对表现](../../results/workflow/office-scheme-d-hybrid-v7/figures/04_paired_seed_stability.png)

**图 3-6　平均优势是否可靠。** [V7 同集逐种子评分](../../results/workflow/office-scheme-d-hybrid-v7/per_seed_metrics.csv)。CPPO 依次为 0.69385、0.68781、0.70148、0.53504、0.69159，平均 0.66196 ± 0.07112，完成率 94.35%。最差种子 45 对 S2 只预留 3.20 分钟，理论值 8.74 分钟。该种子的损失足以使 +5% 档出现四胜一负而均值落后。

![图3-7 固定预算先验偏差](../../results/workflow/office-scheme-d-hybrid-v7/figures/03_signed_bias_response.png)

**图 3-7　何时固定预算更好。** [V7 五档配对差](../../results/workflow/office-scheme-d-hybrid-v7/paired_effects.csv)，图中为五种子均值，各档配对差 SD 均为 0.07112。CPPO 比 +10% 档完成率更高，但平均预留 19.53 分钟，高于该档的 15.48 分钟。额外成本使净奖励落后。原默认和 CPPO 到同集理论参考的差距分别为 0.0858 和 0.0683。五个离散档位不能确定精确的优势分界点。

## 5　结论及第四章入口

本章建立了可执行的连续参数选择和配对归因方法。以双学习率、分头裁剪、8 步更新的 CPPO 为后续研究基础。它在默认及预算低估条件下有平均奖励优势，但未普遍超过较准确的固定先验，训练时间延长也未消除个别状态的预算欠配。完整观测下策略已能从类别码辨认正确路由，下一章必须区分遮掉原型与同时遮掉类别码，并固定决策器检验历史贡献。

## 附录　实验索引与复核入口

|实验编号|研究问题|实验版本|提交版本|原始数据|图表|主要结论|
|---|---|---|---|---|---|---|
|3-E1|联合动作能否执行|早期审查、恢复、V2|`03f9b0b`、`146b653`、`54a1611`|[扫描](../../results/workflow/office-scheme-d-hybrid-v2/preflight/parameter_scan.csv) · [评分](../../results/workflow/office-scheme-d-hybrid-v2/heldout_metrics.csv)|图 3-1、3-2|完成率与净收益可分离|
|3-E2|收益为何不稳|V2、V6|`54a1611`、`ad6e405`|[分段诊断](../../results/workflow/office-scheme-d-hybrid-v6/evaluation/phase_900_1500.csv)|图 3-3、3-4|预算退化可独立发生|
|3-E3|哪些调整有效|V4、V5|`b79aa23`、`d3e3152`|[单项](../../results/workflow/office-scheme-d-hybrid-v4/evaluation/validation_metrics.csv) · [组合](../../results/workflow/office-scheme-d-hybrid-v5/evaluation/validation_metrics.csv)|第 4 节验证数据|保留组合|
|3-E4|延长训练能否泛化|V6|`ad6e405`|[新旧测试](../../results/workflow/office-scheme-d-hybrid-v6/evaluation/test_metrics.csv)|图 3-4|延长并非总有利|
|3-E5|先验敏感性|V7|`0438edf`|[逐种子](../../results/workflow/office-scheme-d-hybrid-v7/per_seed_metrics.csv) · [配对](../../results/workflow/office-scheme-d-hybrid-v7/paired_effects.csv)|图 3-5～3-7|优势有条件|

版本边界：以早期接口审查和合成验证作为 V1 前期证据，未核实单独命名的 V1 正式联合训练档案。V4 协议直接引用 V2，未找到独立的第三章混合动作 V3 数据或提交，留待核验。不能以第四章 V3 填补。

- 环境和模型：[V7 核与源码指纹](../../results/workflow/office-scheme-d-hybrid-v7/environment_check.json) · [协议](../../results/workflow/office-scheme-d-hybrid-v7/protocol.json) · [模型清单](../../results/workflow/office-scheme-d-hybrid-v7/model_fingerprints.json)。第四章继承 [V6 权重目录](../../results/workflow/office-scheme-d-hybrid-v6/fits)内 `cppo--1701` 至 `cppo--1705` 的 `checkpoint-3000.pt`，不筛除种子 45。
- 复验：[V6 训练配置](../../results/workflow/office-scheme-d-hybrid-v6/protocol.json) · [V7 评价脚本](../../scripts/office_scheme_d_hybrid_v7.py) · [复核脚本](../../scripts/verify_office_scheme_d_hybrid_v7.py) · [验收记录](../../results/workflow/office-scheme-d-hybrid-v7/verification.json)。归档验收核对 10 份权重、30 次冻结评价、25 组配对。
