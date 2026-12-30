# Virtual Patient 论文

## Responsive but Interchangeable: Reinforcement Learning Can Erode Individual Voice in Simulated Patients

[论文 PDF](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients.pdf) · [可独立编译的源码包](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients-source.zip) · [LaTeX 主文件](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients.tex) · [目标](../../.agent/GOAL.md) · [本轮实验记录](../experiment/2026-12-28_cross.md) · [引用规则](AGENTS.md)

**以 main 分支为准，不要用标签 `paper-2026-12-28`。** 那一版写于重跑结果之前，把说话方式的丢失写得像每次都会发生。文件名沿用旧标题，便于对照历史。

**问题**　强化学习让模拟患者会回应医生，会不会让不同患者说同样的话？

**主张和证据**

| 主张 | 证据在哪里 |
|---|---|
| 只奖励反应的 GRPO 让患者更会回应医生 | 表 1；gpt-oss-20b 也同意（附录表 second） |
| 说话方式随之难以分辨，两个大小、九次完整训练都这样 | 表 1、图 4；附录表 runs、图 paths。标准先写定，再读新种子 |
| 不用任何读数模型也看得到 | 附录表 information：策略自己的似然，4B 从 1.25 降到 0.25 比特，8B 从 1.05 降到 0.31；九个运行都不超过 0.45 |
| 训练里没有的四种方式和六轮会谈里也会丢 | 附录表 unseen、sessions |
| 不能只用回复变短、固定开头、采样变尖锐来解释 | 图 5；附录表 cut、change、opening、sharpen |
| 反应和丢失都依赖同样的中间层，但去掉这些层后六个副本里五个仍丢声音 | 6.3、附录 app:layers |
| 奖励几乎不偏向丢声音（训练中的直接筛选九次都略负，很弱） | 附录 app:reward-voice |
| 回复前重复说话方式，6 次里带回 3 次 | 表 1、图 6；附录表 remind、places |
| 七个身份奖励里只有干预 3 三个种子都保住声音，DA 少 11.5 点 | 表 1；附录表 history、remedies |
| 0.05 的 KL 惩罚在 4B 保住声音，在 8B 保住大部分（测试集低 1.7 点，不加惩罚低 13.8），但只留下 42% 和 64% 的反应提升 | 表 1、图 5；附录 app:kl、app:withhold，表 margin |
| 两份更新各取一部分相加，4B 测试集上保住 82% 的 DA 收益，声音和训练前一样；8B 上不成立 | 表 1、图 6；附录 app:sum、app:sum-eight |
| 8B 的身份奖励学不会反应，99.8% 的回复加了舞台说明或点评，只看说出口的话，声音的提高少一半 | 6.4；附录 app:stage，图 stage、表 spoken |

**写作时要守住的边界**

- 从第 75 步重跑两次，有一次说话方式又回来了，所以标题写 Can Erode。
- 求和的权重在种子 1 上挑过；对 Qwen3-14B 来说，它不比“每句掷硬币选策略”更好，只有分类器和似然认为更好。两种读数都要写。
- 重复说话方式让未训练模型也涨得一样多，写“部分带回”，不写“修复”。
- 病例识别和 Joint 的下降主要跟着回复长度走，不当主证据。
- 分类器分数高只说明四种方式不同，不说明像真人。
- KL 在 8B 不写“保住”：测试集只低 1.7 点，但按判定标准开发集上三个种子丢两个，两句都要写。
- 距离和斜率单独都决定不了丢不丢，不把其中一个写成原因。
- 8B 一律报所有读完的种子。4B 和 8B 的训练评委不同，只在组内比较。
- 目前没有人工评分。基线的测试结果在设计干预之前已经看过。投稿前仍需[作者核查](submission-checks.md)。

**还在跑（2026-12-30 02:30）**　KL 0.02 和 0.01 的其余种子（4B），KL 0.1 的一个种子（8B），都只在开发集报告。规则在出结果前写进了实验记录。审稿意见怎么处理的见[处理表](../experiment/2026-12-29_review_points.md)。

**开关**　主文件里的 `\negativetrue` 是现在的稿子。`\negativefalse` 对应的旧稿已作废，不再维护。

早期 Verification 稿件存档在 [binding](binding/Verification.pdf)，评测目标和打分方式不同。

## 图表和构建

在项目根目录加载 scripts/env.sh，按[12-21 记录](../experiment/2026-12-21_acl.md)检查旧基线的路径。旧基线的脚本遇到缺失数据会报错。读取新实验的脚本在数据缺失时保留红色短横，不用旧结果填补。

主稿的 `\Ours` 在现稿里显示为 Intervention 7，在旧稿里是 Cross-Patient GRPO，`\Paired` 是 Paired GRPO。脚本从这两个宏读取图例名称。

- analysis.cross_tables 直接读各次运行的汇总和识别读数，写表 1（主表，两种写法各一份），并按目标文件第 4 节打印判断结果。规则同时对 Vanilla 全部种子和同种子两种基准计算，不依赖 analysis.cross 的 `--ours` 参数。它还写一份单种子消融表，现稿没有用。
- analysis.classifier 按患者分折训练分类器并存结果，analysis.acl_manner 读这些结果和两个读者的逐条读数，生成附录的 tables/classifier.tex、voices.tex、voices_dev.tex 和 cut.tex，表 1 的 Classifier 一列也从这里取。输入那几行在 CPU 上现算。
- `PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.acl_voices` 画图 4 的混淆矩阵，矩阵下写各种子互信息的范围。
- analysis.recheck --table 生成附录的 gpt-oss-20b 复核表，行由脚本里的 ROWS 决定。gpt-oss-20b 的说话方式取自 voices 文件，病例取自 traits 文件，两次分开问。
- analysis.cross_change 生成附录的 tables/change.tex：测试集上每个方法、每个种子减去训练前，以及开发集上干预 3 和 7 减去各参照，原始值和等长值并列。8B、干预 3 和 gpt-oss-20b 的新读数齐了会自动加入。
- analysis.acl_interchange 从开发集的换说话方式回复生成附录的 tables/interchange.tex。
- analysis.cross_curves 画附录的早停图（figures/early_stopping.pdf）：开发集 DA 对 Joint、说话方式识别和病例识别，比较 Vanilla 的第 50、75、100、125 步与各版身份奖励，同时写干预的开发集表 tables/interventions.tex 和规则判断的差值表 tables/difference.tex。缺的读数不画点，图上用红字写明还缺几个。
- analysis.acl_length 从训练回复和换说话方式的开发集回复生成附录 B.3 的两张表：按长度控制后的相同率（tables/length.tex），以及各版全对组的另一侧、组内长度差（tables/groups.tex）。
- analysis.acl_silent 统计训练中八条回复奖励全相同、因而没有梯度的组，例如 `$OCD_PY -m analysis.acl_silent cross-8b/vanilla-20261207`。正文的 49% 是三个 4B 种子里八条回复都拿满分的组。
- 附录的打分方式比较表（tables/validity.tex）和版本历史表（tables/history.tex）是手写的，数字来自[本轮实验记录](../experiment/2026-12-28_cross.md)。
- 正文和附录里随种子数变化的数字都是宏，由脚本从读数生成：analysis.eight_values（8B Vanilla）、analysis.runs_table（所有完整运行的判定）、analysis.paths（反应对声音的轨迹图）、analysis.opening_table（开头之后的分类）、analysis.second_table（第二读者读反应）。`bash scripts/acl_report.sh late` 会全部重跑并编译，约一分半。
- 新策略的读数到齐后，先跑 `bash scripts/voice_checks.sh CONFIG RUN BASE SPLIT NAME...`，它不用 GPU，补齐分类器、前 8 个词、开头和开头之后四项。
- analysis.coin 比较求和与“每条提示掷一次硬币选策略”，结果按策略存下来，`--table` 写附录表 coin。
- analysis.same_replies 量“策略还用不用说话方式”：把未训练病人的同一批回复放到四种方式下算似然，比较训练前后的差，画附录图 same_replies。`score` 要用 GPU，策略名可写成 `acl21/vanilla-20261207@50` 指某个检查点；`report` 只重算和重画。
- analysis.ladder 按事先写定的规则判断哪一档 KL 惩罚可以补种子，并画正文图 ladder（反应、声音、似然差保留多少）。先跑 same_replies report。
- analysis.placebo 是对照：Vanilla GRPO，但把每组的奖励随机打乱。
- analysis.chosen 是对照：只在未训练病人拿满分的回复上做 SFT，`--round 2` 再来一轮。analysis.distance 把每个策略离未训练模型多远和它还剩多少声音放在一张表里（附录 distance）。analysis.shared_voice 问训练后的回复听起来像哪种方式，用两个听者（图 shared_voice、表 shared-voice）。analysis.card_use 把病历卡换成别人的，看策略是只对说话方式变钝还是对整张卡都变钝（表 card-use）。analysis.withhold 看保护声音的策略学不会哪些反应（表 withhold）。analysis.price 把奖励直接造成的声音变化和实际变化放在一起比（表 price）。
- analysis.listen 是只约束“听者”的 GRPO：惩罚的不是策略离未训练模型多远，而是从回复猜说话方式的后验变了多少。analysis.listen_rule 按事先写定的规则选强度。
- analysis.tradeoff_eight 画 8B 求和的附录图；analysis.voice_path 画训练回复里声音随更新次数的变化。
- analysis.sharpen 和 analysis.unseen 是两个要用 GPU 的对照（低温采样、训练中没有的说话方式），加 `--table` 只重写表。
- analysis.voice_examples 按“相同回复率居中”的规则选例，生成附录的例子图。
- analysis.acl_review 从逐条判读生成逐病例分数并复算共同阈值。
- analysis.acl_tables 生成附录 D 的分行为测试表、种子间标准差、病例筛查、行为分侧数据和配对差值。
- analysis.acl_latex 统一数值表的分组表头、行距与配色。按各列指标方向标出前两名，相同显示值并列，缺值列不排名。
- analysis.acl_figures 核对训练样本与各 GRPO 方法的提示顺序，生成行为对比、学习曲线与训练耗时图。runs/ocd_rsi/cross-4b 的评测齐全后自动加入本方法。
- analysis.acl_prompts 从实验代码生成附录 I、J 的患者与评委模板。用 `$OCD_PY -m analysis.acl_prompts` 更新模板。尖括号标示示例字段，排版调整不会改变训练和评测指令。
- analysis.acl_appendix 生成重采样、改写、跨评委、人设和耗时明细。
- analysis.acl_evidence 生成匿名数值包和 reproduce.py，只覆盖 Paired GRPO 的分析。analysis.acl_bundle 将 PDF、源码包、数值包与校验清单组装为 acl21 目录下的同名 -review.zip。
- figures/src/teaser.tex 和 figures/src/method.tex 是对话示例和流程图的 TikZ 源文件。图标来自 Fluent UI Emoji（MIT 许可，见 icons/LICENSE）。teaser (c) 的曲线由 analysis/teaser_curve.py 从真实读数生成。运行 bash scripts/draw_figures.sh 重建这两张图。
- make -C docs/paper 重建插图、编译论文、生成最小 LaTeX 源码包，再解压到新目录复编，核对两份 PDF 的正文文本。独立验证现有图表用 bash scripts/package_paper.sh。

临床真实性和人工评委的一致性只能由独立评分支持。匿名问卷及其评分键分开保存在本轮 RAID 的 human 目录。论文源码包不含评分键、患者原始材料或训练权重。
