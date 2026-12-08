# 第三章 · 方案 D 更新间隔与学习率联合验证

**推荐 Standard PPO、每 8 步更新、学习率 0.0001。** 在 3000 回合时，三组种子均达到 100%，从第 2500 回合起的每个已记录检查点也均为五类全对。如果后续实验固定使用 CPPO，优先采用相同的 8 步和 0.0001 配置。

## 实验口径

方案 D、3000 回合、每回合 16 步，以及三组配对种子 `(42,1701)`、`(43,1702)`、`(44,1703)` 保持不变。8、16、32 步间隔均沿用已验证的训练入口。复算并复用 0.0003 的 18 份归档，只有 0.0001 的 18 组从头训练。两档学习率用相同的初始权重、训练轨迹、逐步动作抽样和固定测试集。所有检查点的 Adam 参数组均核对过实际学习率，其他优化器参数一致。测试集共 191 回合、3,056 步，其中 773 步发生类别切换。

第 3000 回合为固定结算点。从第 1000 回合起每 250 回合保存五类工单的决策概率。后期回退指第 2000 回合起的已记录最佳正确率减去第 3000 回合正确率。训练曲线使用实际采样奖励，固定测试集使用最大概率的部门。每次拟合的 PPO 更新在 8、16、32 步下分别是 6,000、3,000、1,500 次，Adam 更新均为 18,000 次。同回合截断和跨回合终止沿用此前的验证口径。

## 联合对照结果

正确率格式为均值 ± 样本标准差，括号内为最差种子的正确率。`pp` 表示百分点。

| 更新间隔 | 学习率 | CPPO 整体正确率 | CPPO 五类全对 | Standard PPO 整体正确率 | Standard PPO 五类全对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 步 | 0.0003 | 72.50% ± 23.85 pp（57.40%） | 1/3 | 66.47% ± 12.66 pp（58.25%） | 0/3 |
| 8 步 | 0.0001 | 94.16% ± 10.11 pp（82.49%） | 2/3 | 100.00% ± 0.00 pp（100.00%） | 3/3 |
| 16 步 | 0.0003 | 40.60% ± 1.76 pp（39.30%） | 0/3 | 55.62% ± 12.05 pp（41.75%） | 0/3 |
| 16 步 | 0.0001 | 46.43% ± 12.35 pp（36.45%） | 0/3 | 73.12% ± 13.73 pp（57.26%） | 0/3 |
| 32 步 | 0.0003 | 87.85% ± 21.05 pp（63.55%） | 2/3 | 79.44% ± 21.41 pp（57.26%） | 1/3 |
| 32 步 | 0.0001 | 79.44% ± 21.41 pp（57.26%） | 1/3 | 94.16% ± 10.11 pp（82.49%） | 2/3 |

- **学习率与间隔有交互。** 降至 0.0001 后，CPPO 在 8、16、32 步下的配对平均变化分别为 **+21.66、+5.84、−8.41 个百分点**。Standard PPO 在三个间隔都提高，分别为 **+33.53、+17.51、+14.73 个百分点**。16 步的低学习率 CPPO 仍有三组后期回退，最差种子的末点也低于原配置。32 步的低学习率 CPPO 有两组后期回退，最大回退为 42.74 个百分点。
- **收敛与回退。** 8 步、0.0001 的 Standard PPO 在 1000、2000、3000 回合前最后 100 回合的平均每步奖励为 **0.780、0.947、0.994**。三个种子从第 2500 回合起在每个已记录检查点都达到五类全对，末点切换步也全部正确。相同设置下，CPPO 在第 1000 回合曾三组全对，末点只有两组全对。种子 42 从峰值回退 **17.51 个百分点**，最差种子的末点为 82.49%。
- **CPPO 的相对优势取决于配置。** 0.0003、32 步时，CPPO 平均领先 Standard PPO **8.41 个百分点**，两胜一平。降到 0.0001 后，CPPO 在三个间隔的均值均低于同配置的 Standard PPO，差距分别为 **5.84、26.69、14.73 个百分点**。
- **推荐依据。** 8 步、0.0001 的 Standard PPO 同时具有本轮最高均值、最高最差种子、零跨种子标准差和零末点回退。对 CPPO，同一参数组相比此前的 32 步、0.0003，把最差种子从 63.55% 提到 82.49%，把标准差从 21.05 降至 10.11 个百分点，仍需保留对后期回退的检查。

新增 18 次正式训练耗时 362.95 秒。所有低学习率权重、与归档配对的逐步日志和测试评分均已通过复算，每个更新间隔的三组 CPPO 权重均可用现有加载器重载。

## 图表和复现

| 图表 | PNG | PDF |
| --- | --- | --- |
| 更新间隔和学习率的训练曲线 | [PNG](../../results/workflow/office-d-lr-001/plots/01_learning_curves.png) | [PDF](../../results/workflow/office-d-lr-001/plots/01_learning_curves.pdf) |
| 参数组合性能热力图 | [PNG](../../results/workflow/office-d-lr-001/plots/02_joint_accuracy_heatmap.png) | [PDF](../../results/workflow/office-d-lr-001/plots/02_joint_accuracy_heatmap.pdf) |
| 逐种子配对正确率 | [PNG](../../results/workflow/office-d-lr-001/plots/03_paired_seed_accuracy.png) | [PDF](../../results/workflow/office-d-lr-001/plots/03_paired_seed_accuracy.pdf) |

[配置与初始化指纹](../../results/workflow/office-d-lr-001/formal/metadata.json) · [原 18 组复核](../../results/workflow/office-d-lr-001/formal/archive_verification.json) · [联合统计](../../results/workflow/office-d-lr-001/formal/summary.json) · [逐种子与检查点记录](../../results/workflow/office-d-lr-001/formal/milestone_scores.csv) · [新权重与逐步日志](../../results/workflow/office-d-lr-001/formal/fits) · [重载复算](../../results/workflow/office-d-lr-001/formal-verification.json)

```sh
run_dir=results/workflow/office-d-lr-001/formal
.venv/bin/python -B -m scripts.office_scheme_d_lr verify "$run_dir"

replay_root=$(mktemp -d /tmp/office-d-lr.XXXXXXXX)
.venv/bin/python -B -m scripts.office_scheme_d_lr run "$replay_root/formal"
.venv/bin/python -B -m scripts.office_scheme_d_lr verify "$replay_root/formal"
.venv/bin/python -B -m scripts.plot_office_scheme_d_lr "$replay_root/formal" "$replay_root/plots"
```

本报告结论限定于方案 D 的合成工单仿真。
