# V3 单 Agent 实验交付

四阶段程序验收 PASS。末节 BLOCKED 仅对应旧原生多角色身份门禁。详见[研究报告](docs/reports/chapter4_scheme_d_gru_cppo_v3.md)。

## 1. 任务目标
研究初始化、训练顺序和重建约束。

## 2. 物理模型与假设
仅合成办公方案 D，18 核心文件不变。

## 3. 最终执行方案
按 PLAN.md 固定五种训练方式和 V1 固定对照。

## 4. 仿真参数与运行环境
原项目 Python 3.12、PyTorch、NumPy、Matplotlib、Pillow。五种子按本机进程执行数值计算，单 Agent。每次 307200 步。

## 5. 仿真结果
D 综合平均最高 0.60155，C 从零组最高 0.58620，A 跨种子 SD 最低。E 十次均选回初值。

## 6. 独立验证与验收证据
各阶段 verification.json 分离程序核验，11 张图、26 项回归通过。无独立原生代理签名。

## 7. 错误及修正记录
第一次只读核查早于最后拟合写盘，见 logs/early_read.log。待全部记录齐备后完整复核通过。无训练重跑。图形缓存警告未影响 PNG 和 PDF 文件。

## 8. 不确定性与局限性
初值效应与目标冲突无法等同。历史 3000 回合独立计时不可得。有限样本，详见报告。

## 9. 复现方法
在独立检出和原依赖下运行。只读验收可直接运行末行测试。若从头复现，请使用新的 V3 输出目录（先将已有 V3 结果目录整体移至备份位置），保留 V1/V2 归档。在全新执行前重新登记工作流起始时间。计时和文件哈希可能随平台变化。

```sh
set -e
r=results/workflow/chapter4-scheme-d-gru-cppo-v3
mkdir -p "$r/logs"
python -B -c 'from scripts.agent_workflow import *; import time; p=Path("FEEDBACK.json"); s=read_json(p); s.update(started_at=time.time(),block_reason=None,block_evidence=None); write_json(p,s)'
python -B -c 'from scripts.chapter4.scheme_d_gru_cppo_v3 import *;v6.v5.v4.setup_torch();phase1()'
python -B -c 'from scripts.chapter4.verify_scheme_d_gru_cppo_v3 import *;v6.v5.v4.setup_torch();verify1()'
python -B -c 'from scripts.chapter4.scheme_d_gru_cppo_v3 import phase2;phase2()'
python -B -c 'from scripts.chapter4.verify_scheme_d_gru_cppo_v3 import *;v6.v5.v4.setup_torch();verify2()'
python -B -m scripts.chapter4.evaluate_scheme_d_gru_cppo_v3 test
python -B -m scripts.chapter4.evaluate_scheme_d_gru_cppo_v3 verify
python -B -m scripts.chapter4.analyze_scheme_d_gru_cppo_v3
python -B -m scripts.chapter4.audit_scheme_d_gru_cppo_v3
python -B -m unittest -v tests.test_chapter4_scheme_d_gru_cppo_v3 tests.test_chapter4_scheme_d_gru_cppo_v2 tests.test_chapter4_scheme_d_gru_cppo_v1 tests.test_office_scheme_d_hybrid_v7
```

## 10. 最终状态

BLOCKED
