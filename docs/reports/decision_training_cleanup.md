# 单步与多步决策本地清理记录

清理基于本地提交 `59c65e7c44c0003290e54aa9beec945b0d2d02ea`，该提交保存了[训练说明](../decision_training.md)、训练与评测入口及当前实验产物。

## 归档范围

- 归档 Task 036、036-fix、036-fix2、037 的旧校准逐试验明细、诊断表和运行日志。各任务的结论、汇总、运行所需锁定配置和候选配置仍可在原目录查阅。
- 归档早期评价、FDC 校准和高强度仿真的五组试跑结果及对应日志。此范围与当前单步训练、多步回放、工单对照无运行时依赖。
- 共移出原目录 98 个文件，含 69 个 Git 跟踪文件和 29 个本地实验输出。原始大小 226,021,993 字节，压缩归档 20,876,473 字节。

归档位于 `results/local_git/decision-training.5IShRa/retired-experiments.tar.gz`，SHA-256 为 `d623993fd94e85e37063bf5bac7eaec0fd3c2a4bf11d50ade45a90b76259f7d7`。同目录的 `retired-files.csv` 记录各文件原路径、大小、跟踪状态和 SHA-256。归档条目逐项核对通过，可先解压到空目录再恢复所需文件。

## 清理后核验

- `.venv/bin/python -B -m unittest discover -s tests -v` 共 19 项测试，清理前后均通过。
- 重新运行归档近优命中评测，`by_position.csv`、`paired_reward.csv` 和 `checks.json` 与清理前逐字节一致。
- 从已保存的工单实验原始记录重绘两张对照图，图像与保存版本逐字节一致。

本地 Git 包包含 `local/decision-training-before-cleanup` 和 `local/decision-training` 两个引用。其基点为原工作区的 `eeab32203f7e5bab0993af3f19c03e9ef26603ab`。
