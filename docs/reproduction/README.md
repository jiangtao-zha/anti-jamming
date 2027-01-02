# 新工作树接手指南 · 第 3、4 章

截至 2027-01-02，当前工作是论文合稿和证据核对。先读论文，再核验已有数据。没有已批准的 V8、V5 或新训练计划。科学验收通过仅表示规定的检查通过，不能据此断言训练收敛或统计显著。

## 前十分钟

1. 从[材料索引](https://github.com/jiangtao-zha/anti-jamming/blob/task/chapter3-chapter4-research-summary-v3/论文材料索引.md)进入论文分支。先读 docs/thesis/thesis_alignment.md，再读 chapter3_thesis.md 和 chapter4_thesis.md。两份 research_summary 文档供查公式、实验索引及反例。根目录两个中文材料夹是可复制的排版副本。
2. 核对工作树和提交。下文 CH3、CH4 是两个独立仓库根目录，不是 results 子目录。按实际路径修改。已有 main、ch3、ch4 时，论文树是第四棵。无需等待结果下载即可阅读。
3. 下载结束先运行只读核验。缺文件先查稀疏检出范围、下载日志、Git 对象和工作区文件。分块下载完成不等于工作树已展开。核验通过再决定是否需要模型重放。

```sh
# 在含本指南的 main 或论文工作树根目录执行
CH3="$HOME/Documents/anti-jamming-ch3"
CH4="$HOME/Documents/anti-jamming-ch4"
git worktree list
git -C "$CH3" rev-parse HEAD   # 0438edf4c0cc93d48a1e0a95a5a4c125c6dd9fd5
git -C "$CH4" rev-parse HEAD   # eca808cef3a3eb59f415e1082f585c3b74366a4e
python3 -B docs/reproduction/check_archive.py --ch3 "$CH3" --ch4 "$CH4" --list-core
```

[只读核验程序](check_archive.py)只需 Python 3.11 以上，可单独传任一章。它从工作树读取文件，检查 18 项源码及两章清单的一致性、V7 十份权重与图、V3 非根目录交付文件、V4 交付清单与四阶段指纹，按五组种子复算关键均值。错误时返回非零并列出首批异常路径。它不联网、不改写文件、不执行训练或推理，也不替代独立审查。清单来自本地，须先确认提交和工作区差异。V7 没有逐项覆盖所有原始数据的统一清单。

### 部分克隆的最小阅读集

若已有论文树则直接使用。只读新建示例如下，在现有克隆根目录运行。分支未包含在浅克隆默认 refspec 时显式获取。稀疏检出只限制工作树展开，部分克隆是否节省下载量取决于服务端。

```sh
set -e
b=task/chapter3-chapter4-research-summary-v3
git fetch --depth=1 --filter=blob:none origin "refs/heads/$b:refs/remotes/origin/$b"
git worktree add --detach --no-checkout ../anti-jamming-thesis "origin/$b"
git -C ../anti-jamming-thesis sparse-checkout set --cone docs 第3章_论文材料 第4章_论文材料
git -C ../anti-jamming-thesis checkout --detach "origin/$b"
```

锥形模式也检出根目录文件。两份材料包内 11 张图无需 results 即可查看。docs/thesis 原稿部分图片指向 results。不要在仅有文档的工作树里运行实验。旧版 main 如未包含本指南，可从新论文树调用检查器。

## 研究对象与证据（Q1～Q4、Q12）

论文以目标跟踪阶段的雷达抗干扰决策为背景。本轮实验使用独立的方案 D 合成工单，5 类、15 个组合状态、每回合 16 步。两章共享状态转移、动作映射及奖励。完整观测指约定输入均可见，驻留阶段和实际需求仍不可见。路由正确率、完成率和奖励不能折算为雷达检测、测距或跟踪性能。既有雷达方向受阻记录不构成 V7 合成任务的验收状态。绪论中离散参数组合和显式间隔编码的计划与现有实现有差别，合稿前须核对。

|需要回答的问题|优先入口|
|---|---|
|下一步做什么|main、工作流或论文分支的 README 顶部，随后读论文材料索引。实验快照里的 README 可能更早|
|论文如何表述|论文分支 docs/thesis 的正文和衔接说明。技术档案中早期未找到的第三章 V3 已在独立分支 522b8d8 找回|
|实验实际做了什么|按对应提交查看源码、配置、原始数据、逐阶段核验，再对照报告。若矛盾，保留差异并追查，不能以报告摘要覆盖机器证据|
|任务及流程是否通过|对应提交的 TASK、PLAN、RESULT、FEEDBACK 与验收文件。不同分支的根文件指向不同任务|
|历史背景|ROADMAP 的早期雷达基线及旧报告按原版本保留。无需迁移旧文件或把整个项目改写为工单项目|

### 两章复核基准

- [第三章 V7 报告](https://github.com/jiangtao-zha/anti-jamming/blob/0438edf4c0cc93d48a1e0a95a5a4c125c6dd9fd5/docs/reports/office_scheme_d_hybrid_v7.md)。V2 后有独立 V3，V4 比较单项，V5 组合连续头学习率与分头裁剪，V6 扩展种子与时长。V7 直接评价 V6 的 3000 回合检查点。五档预算 −10%、−5%、默认、+5%、+10% 的联合减固定奖励分别约 +0.10179、+0.05339、+0.01751、−0.01381、−0.03864。+5% 时仍四胜一负，均值受最差组影响。不能以早期三组结果替代五组结果。
- [第四章 V4 报告](https://github.com/jiangtao-zha/anti-jamming/blob/eca808cef3a3eb59f415e1082f585c3b74366a4e/docs/reports/chapter4_scheme_d_gru_cppo_v4.md)。V1 冻结原决策器，V2 追加训练 30 次验证均选回初值，V3 探索初始化，V4 零训练。V3-D 是验证集锁定的综合候选（0.588790 对 V1 的 0.585885）。V1 是隔离历史贡献的对照。整帧缺测 V1 较零填充和上一帧分别 +0.09937、+0.05713，逐种子平均恢复 50.68%，部分缺测较零填充 −0.07006。以上均为非零条件全位置统计，不能与仅缺测位置混用。
- 结果目录以 results/workflow 为根。V7 使用 office-scheme-d-hybrid-v7/verification.json 的 status。V4 使用 chapter4-scheme-d-gru-cppo-v4 下 environment、validation、test、analysis 四份 verification.json 的 verdict 和 scientific_acceptance.json。选型阶段命令叫 select，目录叫 validation。delivery_manifest.json 并非所有版本通用。只对实际列入校验的文件断言指纹约束。

## 隔离复现（Q5、Q6、Q11）

阅读与只读核验无需重装环境。正式复现优先另建虚拟环境，对齐 Python 3.12.13、CPU 推理、torch 2.12.0、numpy 2.4.5、matplotlib 3.10.9，并备齐 Pillow、SciPy。原机绘图使用 macOS 黑体。现有 Python 3.11 与不同依赖可用于诊断，不能预先承诺数值、序列化文件或图片逐字节一致。不要修改容差或重写历史摘要来消除差异。

只读快照保持 detached HEAD 即可。修改前从正确基准创建任务分支。下两段分别在独立 shell 内运行，先将 CH3、CH4 设为上文的绝对路径，PY 设为复现环境解释器的绝对路径。使用空目录，保存完整标准输出和错误输出。禁止 python -O，以免关闭源码中的断言。

### V7 冻结评价

```sh
set -eu
cd "$CH3"
test "$(git rev-parse HEAD)" = 0438edf4c0cc93d48a1e0a95a5a4c125c6dd9fd5
run_dir=$(mktemp -d "${TMPDIR:-/tmp}/v7-replay.XXXXXX")
echo "$run_dir"
"$PY" -B -m scripts.office_scheme_d_hybrid_v7 prepare "$run_dir"
"$PY" -B -m scripts.office_scheme_d_hybrid_v7 evaluate "$run_dir"
"$PY" -B -m unittest discover -s tests -p 'test_office_scheme_d_hybrid_v[67].py' -v
"$PY" -B -m scripts.plot_office_scheme_d_hybrid_v7 "$run_dir"
"$PY" -B -m scripts.verify_office_scheme_d_hybrid_v7 "$run_dir"
```

检查新目录 verification.json，预期 10 份权重、30 项冻结评价、25 项配对差。上游依赖不止 V7 目录，包括 V6 权重与更早训练证据。不要用新结果替换第四章读取的历史文件。

### V4 重新生成（仅在需要完整推理重放时）

原程序固定写入 V4 路径。先检查 V4 原始归档，再复制已下载的完整快照至空目录，排除旧 V4 输出。保留全部上游结果及原版 TASK、PLAN。以下命令需要 rsync 和额外磁盘空间。只做材料核对时跳过本段。

```sh
set -eu
cd "$CH4"
test "$(git rev-parse HEAD)" = eca808cef3a3eb59f415e1082f585c3b74366a4e
scratch=$(mktemp -d "${TMPDIR:-/tmp}/v4-replay.XXXXXX")
echo "$scratch"
rsync -a --exclude='/.git' --exclude='/.venv' --exclude='/.setup_logs' \
  --exclude='/results/workflow/chapter4-scheme-d-gru-cppo-v4' ./ "$scratch/"
cd "$scratch"
run=results/workflow/chapter4-scheme-d-gru-cppo-v4
test ! -e "$run"
mkdir -p "$run"
for stage in environment select test; do
  "$PY" -B -m scripts.chapter4.scheme_d_gru_cppo_v4 "$stage"
done
for step in verify analyze plot audit; do
  "$PY" -B -m "scripts.chapter4.${step}_scheme_d_gru_cppo_v4"
done
"$PY" -B -m unittest -v tests.test_chapter4_scheme_d_gru_cppo_v4 tests.test_chapter4_scheme_d_gru_cppo_v1 tests.test_chapter4_scheme_d_gru_cppo_v2 tests.test_office_scheme_d_hybrid_v7
```

按[原交付记录](https://github.com/jiangtao-zha/anti-jamming/blob/eca808cef3a3eb59f415e1082f585c3b74366a4e/RESULT.md)核对选型 D、测试统计 23760 行、汇总 7524 行、配对 15048 行、6 组图及 27 项测试。该流程生成阶段证据，不重签历史交付清单。若只跑回归，可在原 V4 快照根目录单独执行末行。

## 工作流及指纹（Q7～Q10）

保留旧报告、原始数据和工作流配置。执行前读对应任务的 AGENTS.md、TASK、PLAN、LESSONS 和已知反馈。此前单 Agent 是特定任务约束，不能推断仓库永久停用角色分工。V4 科学核验 PASS，native_review 为 false，旧多角色审批 BLOCKED。保留两种状态，不能代签或宣称审批通过。新任务按当次明确授权及适用流程处理，记录基准、命令、环境、输出目录、偏差和审查状态。遇到缺件或指纹不符，先报告具体路径并停止依赖步骤。

以下清单来自 V7 environment_check.json 的 v6_core_source_hashes，与 V4 environment/environment.json 的 core 一致。包含 tests、rl_framework 和 results 下的 Python 源码，仅下载 scripts 不够。

```text
results/decision_training/office_600ep/run_project_models.py
rl_framework/config.py
rl_framework/ppo_agent.py
scripts/audit_chapter3_synthetic_actions.py
scripts/benchmark_ticket_routing.py
scripts/chapter4/office_dynamics_de.py
scripts/office_hybrid_optimum.py
scripts/office_hybrid_resources.py
scripts/office_scheme_d_3000ep.py
scripts/office_scheme_d_hybrid_v2.py
scripts/office_scheme_d_hybrid_v4.py
scripts/office_scheme_d_hybrid_v5.py
scripts/office_scheme_d_hybrid_v6.py
scripts/train_synthetic_office_ppo.py
tests/test_office_scheme_d_hybrid_v2.py
tests/test_office_scheme_d_hybrid_v4.py
tests/test_office_scheme_d_hybrid_v5.py
tests/test_office_scheme_d_hybrid_v6.py
```
