# V4 单 Agent 交付

四阶段科学核验 PASS。末节 BLOCKED 仅为旧多角色身份审批，单 Agent 未模拟独立身份。[完整报告](docs/reports/chapter4_scheme_d_gru_cppo_v4.md)

## 1. 任务目标
检验不完整观测、历史补偿和不同决策网络的作用。

## 2. 物理模型与假设
仅限合成办公工单方案 D。18 个原文件不变。

## 3. 最终执行方案
按 PLAN 锁定 V3-D。所有候选冻结，零训练。九种主方法及十三个附加对照。

## 4. 仿真参数与运行环境
沿用项目 Python 3.12、PyTorch、NumPy、Matplotlib、Pillow。五种子本地数值进程，单 Agent。中文图使用 macOS 黑体。验证 80 回合，测试 191 回合各配五份掩码。

## 5. 仿真结果
V1 整帧相对零填充提高 0.09937，部分下降 0.07006。D 选型与模型内部消融分开报告。

## 6. 独立验证与验收证据
environment、validation、test、analysis 各有 verification.json。53,785,600 次决策含重复对照，23,760 行测试统计，7,524 条汇总，15,048 条配对，六张 PNG 与 PDF，27 项回归通过。分离程序重放，未用人工多角色签名。

## 7. 错误及修正记录
首次独立滤波在种子 45 部分缺测、50% 连续 1 步的解析参考有一个连续参数相差 2.98e-8。保留 logs/replay-initial.log 和受阻的 analysis-gated.log。修订验证程序仅允许解析参考连续参数相差一个 float32 刻度，同时要求后验差在 1e-12 内、原滤波重放精确、动作及完成判定不变。全量复验通过，未改动原始记录。

## 8. 不确定性与局限性
无历史和零填充等价，消融存在分布偏移。小分母恢复率不稳定。以配对种子描述一致性。

## 9. 复现方法
只读核验可执行末行。重新生成时使用全新 V4 工作树，保留 V1–V3 存档，将原 V4 结果目录移至备份后执行。

```sh
set -e
mkdir -p results/workflow/chapter4-scheme-d-gru-cppo-v4
for stage in environment select test; do
  python -B -m scripts.chapter4.scheme_d_gru_cppo_v4 "$stage"
done
python -B -m scripts.chapter4.verify_scheme_d_gru_cppo_v4
python -B -m scripts.chapter4.analyze_scheme_d_gru_cppo_v4
python -B -m scripts.chapter4.plot_scheme_d_gru_cppo_v4
python -B -m scripts.chapter4.audit_scheme_d_gru_cppo_v4
python -B -m unittest -v tests.test_chapter4_scheme_d_gru_cppo_v4 tests.test_chapter4_scheme_d_gru_cppo_v1 tests.test_chapter4_scheme_d_gru_cppo_v2 tests.test_office_scheme_d_hybrid_v7
```

## 10. 最终状态

BLOCKED
