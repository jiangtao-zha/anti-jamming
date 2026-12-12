# 第四章 V2 验收记录

四阶段科学验收 PASS。末节 BLOCKED 对应旧工作流的多角色签审和跨会话时限。用户指定单 Agent，未虚构审批。[完整报告](docs/reports/chapter4_scheme_d_gru_cppo_v2.md)

## 1. 任务目标
从 67025a5 比较 A 冻结、B 输出头与 Critic、C 端到端三种新增训练方式。

## 2. 物理模型与假设
仅合成办公工单模型 D。18 个源码指纹、V7 权重、V1 历史和缺测接口全部复验。无真实系统推论。

## 3. 最终执行方案
A0 留档。三组同目标同预算，B 冻结 Actor 共享层，全部冻结归一化运行统计量。选点与末轮诊断分开。

## 4. 仿真参数与运行环境
Python 3.12.13、PyTorch 2.12.0、NumPy 2.4.5。5 对种子，2 种缺测类型，16 场景，16 步回合。训练、验证、测试分别为 100、80、191 回合。详见 PLAN.md。

## 5. 仿真结果
30 次验证均选初值，平均奖励 0.589849。末轮 A/B/C 为 0.532697、0.531878、0.527084。未观察到稳定提升。

## 6. 独立验证与验收证据
各 stage 目录 verification.json、末轮 terminal_verification.json 和 logs/regressions.log 可查。分离程序复核 36,000 次更新、6,054 行汇总及八张图。21 项回归通过。

## 7. 错误及修正记录
F-CH4-V2-001 已关闭。仅修正 float32 范数归约校验容差，原始失败记录及复核见 logs。训练及环境未改。

## 8. 不确定性与局限性
五种子共享测试集，观察到的退化限于当前目标和预算。科学验收约在第 1485 秒完成。断线恢复后归档与回归已超过 3600 秒，未增加训练。

## 9. 复现方法
在单独检出中使用相同依赖和归档的 V1 复核与协议文件。避免覆盖原数据。末轮诊断在主测试之后、第四阶段之前运行。

```sh
set -e
r=results/workflow/chapter4-scheme-d-gru-cppo-v2
for i in 1 2 3; do
  python -B -m scripts.chapter4.scheme_d_gru_cppo_v2 phase$i "$r"
  python -B -m scripts.chapter4.verify_scheme_d_gru_cppo_v2 "$i" "$r"
done
for action in run verify; do
  python -B -m scripts.chapter4.terminal_checkpoint_diagnostic_v2 "$action" "$r"
done
python -B -m scripts.chapter4.analyze_scheme_d_gru_cppo_v2 "$r"
python -B -m scripts.chapter4.verify_scheme_d_gru_cppo_v2 4 "$r"
python -B -m unittest -v tests.test_chapter4_scheme_d_gru_cppo_v2 tests.test_chapter4_scheme_d_gru_cppo_v1 tests.test_office_scheme_d_hybrid_v7
```

## 10. 最终状态

BLOCKED
