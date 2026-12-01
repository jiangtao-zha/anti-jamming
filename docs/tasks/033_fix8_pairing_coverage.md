# Task 033-fix8 配对覆盖和动作精简

## 目标与依据

基于 033-fix7 的快照，继续寻找剩余场景的首选方法，复核已有的三组配对，并从可比动作中识别冗余设置。必读 `AGENTS.md`、`ROADMAP.md`、`docs/tasks/033_fix6_remaining_calibration.md`、`docs/reports/033_fix7_pairing_snapshot.md` 和 `validate_evaluation.py`。

## 运行协议

- 沿用 Phase 1 已通过统一 JSR 契约的七类场景和原 17 个可比动作。新增两类通用接收端处理候选，分别是全窗频谱收缩和短时谱收缩，每类两档收缩强度。候选在所有场景和强度下使用同样的输入接口。
- 物理参数、观测长度、噪声和评价口径统一由现有 Phase 1 路径提供。每个场景、JSR、种子只生成一次回波。配置、观测、纯目标输入及模板有指纹核对。
- 开发集使用种子 73200–73223，留出集使用 73600–73647。每类四档等权以及逐档均预先冻结首选，留出只验证已冻结候选。已有三组的原设置另行复核。
- 沿用平均 ΔSINR 超过 0.2 dB、检测率不低于 Identity、纯目标平均变化大于 −1 dB 且无目标擦除的门槛。配对领先以种子重采样得到的 95% 下界大于零判定。同一家族的多个设置只占一个家族。记录假峰与距离误差。
- 精简建议限于本轮开发与留出都逐样本输出一致的同家族设置。保留固定快照、算法实现及 RL 接口，所有改动限定在候选和离线评测路径。

## 验收与复跑

报告环境一致性、每类的总体及逐档结果、独立家族覆盖和可合并设置。失败和并列均保留证据。

```bash
.venv/bin/python -B -m unittest discover -s tests -v
pairing_results=$(mktemp -d /tmp/033-fix8-replay.XXXXXX)
.venv/bin/python -B -m scripts.evaluate_pairing_coverage development --output-dir "$pairing_results"
.venv/bin/python -B -m scripts.evaluate_pairing_coverage holdout --output-dir "$pairing_results"
```
