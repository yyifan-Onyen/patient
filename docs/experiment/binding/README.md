# Virtual Patient 同一句复述下的确认与纠正

[责任研究核对](responsible.md) · [固定词序](scope.md) · [精简审稿版](../../paper/binding/Verification-review.pdf) · [完整稿](../../paper/binding/Verification.pdf) · [TeX](../../paper/binding/paper.tex) · [逐轮日志和登记](protocol.md) · [首轮复核](review-1.md) · [第二轮审稿](review-2.md) · [第三轮审稿](review-3.md) · [人工盲读计划](readers.md) · [判断和事实的顺序](field-order.md)

本轮重新构造了合成病例，不把旧版 v6 的分数与新指标直接比较。已知且愿意说明的事实用于四格核对。记不清或拒绝披露分别评测。任务衡量对可见记录的忠实度，不验证人类患者的临床可信度。所有开发观察只用于探索，正式主结论以两个尺寸全部收据通过后计算的结果为准。

[两份记录不一致](recordings.md)把选择来源与定位事实分开检验。已核对两组模型的十六题结果、额外对照和稀有退步的区间。

[整组示范收集](supply.md)检验调换采样顺序的上限。三个离线池的逐索引重放、成套正例和正负例覆盖率、独立复算包都已完成。

**跨来源日记研究**　[登记与结果](multisource.md)覆盖四份公开测试集、64 个新月份批次以及 96 个只改变一项社交计划的新批次。第三项研究公开了原生成器的词表捷径。只用训练月度回答可以识别全部 20 种名称的分组，在新数据上完整恢复两道题。混淆三个名称后，答案变化的配对全对率只有 26.54%。不得把这个任务的精度当作生成式患者的能力。

在[遮去活动名称的补充试验](hidden-names.md)中，第一轮逐人约束没有通过随机邻边复核。第二轮固定新的计价和求解方法，再生成 23,040 个人物。两种输入、两种交换方式都通过了加权改善与不变题损失小于 2 点的联合判据。按所有交换计算的普通联合正确率下降 0.31 和 0.50 点。

[从月度答案学习每日概率](daily.md)在 128 批新的生成记录上检验先做单日判断的代价。四题全对率提高 3.81 点。月度预测准确不保证逐日复原。新批次与原生成器共享模板和报告机制。

[公开关系记忆](retention.md)检验怎样在写入时重新排列清单，并在回答前还原原始位置。4B 与 8B 在 B 和 NatRel 的变更题上均高于列入比较的查询前压缩状态基线。若允许改变读者，显式查表就能全部答对。

## 停止时的状态（补写于 2026-12-31，依据 `runs/bind27`）

2026-12-28 11:05 暂停，没有再启动，最后的任务在 10:45 停下（8B 官方 PPO 种子 37，8B 打乱信号种子 47）。暂停的原因是配对采样在开发集上两个尺寸都输给 DPO（见[12-28 记录](../2026-12-28_cross.md)）。

- 登记的 12 份收据只齐了 4 份：两个尺寸的核心评测（core）和改写与会话（transfer），在 `registry/complete-{4,8}-{core,transfer}.json`。补充训练、回答接口、PPO、定向采样四块没有完成。
- 因此**测试集的主比较从未计算**，`summaries/test/contrasts.json` 不存在。开发集的 `summaries/dev/contrasts.json` 标为未完成，只能用于探索。
- 论文草稿里的主比较用的是开发集。

## 研究设计

每组包含两个经历和两种医生复述。每次模型只见其中一个组合。两种经历里两个候选词均出现。主测试有 240 张卡和 960 组。每组四格，每格独立采样 8 次。每个训练种子内先求四个成功比例的乘积，再按病例求均值。基础提示下的真实配对减打乱配对是主比较。与均匀、难度和标准 GRPO 的比较均需另报。遮词接口改变了回答要求，接口收益不能归功于采样。

| 问题 | 检查入口 |
|---|---|
| 如何避免词汇新颖性捷径 | `binding.task`、`overlap`、`prose_audit`、`novelty` 检查词袋、近重复、留出来源和词对复用。 |
| 优先采样实际改变了什么 | `curriculum`、`matched`、`direction`、`initial_value`。重建抽样清单，在独立回复池比较唯一失败与同组奖励能否有变化。 |
| 是训练退化还是输出未被接受 | `trajectory`、`horizon`、`filled`、`log_contract`。完整填句只作敏感性分析，保留训练和评分规则的差异。 |
| 对照方法和成本是否完整 | `grid`、`freeze`、`analysis`、`rankings`、`time_audit` 和 `expenditure`。手写解析器必须保留。单次样本量与实际 GPU 成本分别报告。 |
| 改写、口语、追问能否迁移 | `transfer`、`prose`、`update`、`path_scope`。多次读取的确定性策略另列，不能与一次生成混排。 |
| 编辑是否牺牲原先正确的回答 | `transpose`、`witness`、`protect_turn` 和 `mic`。整组保护、单题保护与拒绝披露是三种不同条件。 |
| 错误能否接受 | `analysis`、`sensitivity`、`draw_pairs`、`privacy` 和 `human`。主检验对两尺寸校正，各尺寸误拒、集合外错误和拒绝时披露的增幅上界均须不超过 2 个百分点。 |

## 已固定的主评测规模

每个尺寸登记 117 个参数更新任务，另有 12 个正反馈迁移实验。主登记的六个块各有独立收据，同一权重在多个条件评测只算一次训练。下表是设计所需的评测列数，不能当成已完成数。

| 评测块 | 4B | 8B |
|---|---:|---:|
| 核心评测 core | 186 | 150 |
| 补充训练 augment | 171 | 171 |
| 改写与会话 transfer | 279 | 243 |
| 回答接口 form | 72 | 72 |
| PPO | 18 | 18 |
| 定向采样 direction | 18 | 18 |
| 合计 | 744 | 672 |

主登记计划包含 14,451,744 和 13,103,520 次生成。补充诊断另计。项目 RAID 根为 `$OCD_RAID`。计划在 `runs/bind27/registry/plan.json`。训练规格和权重由 `weights-*.json` 登记。`complete-*.json` 保存分块完整性证明。技术性修订记录见[评分范围](estimands.diff)及[PPO 规格验证](validator-v2.diff)。

## 本地复核

代码已从当前分支移除，下面的命令要在[归档标签](../archive.md)的检出目录里运行。不需要模型和显卡的检查是 `python -m binding.aside_score test`，它只用构造的输入。

从患者仓库根目录运行。只读检查可显示缺项列表。`--verify` 验证已完成训练的代码和预算，并重新核验已有收据。它不启动推理或比较测试分数。

```bash
source binding/job.sh 4
export CUDA_VISIBLE_DEVICES=""
"$PY" -m binding.inventory --verify
"$PY" -m binding.inventory --details
```

在主登记的 12 份收据全部齐备后运行如下命令复算。所有结果保存在 `runs/bind27` 下。主比较和各项风险分别在 `summaries/test/contrasts.json` 与 `summaries/test/scores-{4,8}.json`。未收回的人工表单不计入任何人的评分数据。

```bash
"$PY" -m binding.freeze check
"$PY" -m binding.analysis_json --split test
"$PY" -m binding.main_result test
"$PY" -m binding.replication test --trajectories
```

用 `binding.warning_audit` 核查回复并运行 `binding.replay_redact <split> <sha256>` 校验遮盖后的审阅副本。原始包只作本地受限复核。开发集已通过的副本见[核对记录](responsible.md)。解压该副本 `runs/bind27/replication/<split>/<sha256>/Verification-analysis.zip`，在包根目录用 Python 3.11 和 NumPy 2.3.5 运行 `python -I -B replay.py --trajectories`。离线复算从已生成的短回复出发，重建抽样顺序、四格分数和统计检验，再逐条比对两套评分器。原始患者人设和文体段落不在该包里。它不能复现模型优化、真实聊天提示或临床评审。

## 稿件检查

```bash
bash docs/paper/binding/build.sh
"$PY" -m binding.manuscript docs/paper/binding/Verification.pdf \
  docs/paper/Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients.pdf
```

排版、参考文献、匿名和字体审计及源包位于 `runs/bind27/typeset/audit/<sha256>/`。自动检查与项目内审都不等同于独立同行评审。所有外部发布或投稿均未执行。
