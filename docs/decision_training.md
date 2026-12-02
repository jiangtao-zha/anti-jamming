# 工单马尔可夫训练记录

在独立的工单分派任务中，使用项目的 `PPOAgent` 比较 CPPO 和 Standard PPO。

## 当前多步训练

| 项目 | 设置 |
|---|---|
| 环境 | 五类工单、五个部门。类别以 70% 的概率延续，其余概率均分给其他类别。每回合 16 个交互步。 |
| 观测 | Standard PPO 接收五维类别标签。CPPO 额外接收 `2 × 64` 的合成工单特征，并由一维 CNN 提取特征。 |
| 每次拟合 | 600 个回合、9,600 个交互步。选中正确部门得 1 分，其余得 0 分。 |
| 更新 | 分别每 8、16、32 步更新 PPO，对应 1,200、600、300 次 PPO 更新。各组均使用 3 个 epoch 和 8 条样本的小批次，累计 3,600 次 Adam 更新。 |
| 评测 | 每组 3 次配对拟合。固定留出由 192 个回合、3,072 步组成，其中 863 步是类别切换首步。 |

1. 生成训练和留出轨迹，在同一配对种子内用相同训练轨迹比较两种模型和三个更新间隔。
2. 策略按当前观测采样动作，记录当步实得奖励、动作概率和价值估计。每 8 步组在回合中点更新时，训练目标接入下一步价值估计。
3. 按对应间隔调用 `PPOAgent.update`，定期在固定留出集上用最高概率动作统计切换首步命中率。训练奖励图按连续 160 步统计实际 0/1 奖励。

每 8 步更新时，三次拟合的最终切换首步命中率均值分别为 CPPO 100%、Standard PPO 86.29%。每 16 步时分别为 52.30%、59.98%，每 32 步时分别为 87.41%、73.70%。[六组结果汇总](../results/decision_training/office_600ep/results/ticket-cppo-600ep-summary.csv)

[实得奖励图](../results/decision_training/office_600ep/results/ticket-cppo-600ep-rewards-by-update-interval.png) · [切换首步命中率图](../results/decision_training/office_600ep/results/ticket-cppo-600ep-hit-rate-by-update-interval.png)

## 复核工单试验

源脚本、每个种子的配置、原始 0/1 奖励和评测检查点随结果保存。以下命令在仓库根目录执行，将复现结果写到新目录。

```sh
office_source=results/decision_training/office_600ep
office_run=$(mktemp -d /tmp/office-600-reproduce.XXXXXX)
cp "$office_source/run_project_models.py" "$office_source/plot_and_check.py" "$office_source/plot_by_interval.py" "$office_run/"
for pair in 0 1 2; do
  PYTHONPATH=. .venv/bin/python -B "$office_run/run_project_models.py" --pair "$pair"
done
mkdir "$office_run/results"
PYTHONPATH=. .venv/bin/python -B "$office_run/plot_by_interval.py"
```
