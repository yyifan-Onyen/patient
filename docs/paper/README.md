# Virtual Patient 论文

## Responsive but Interchangeable: Reinforcement Learning Erodes Identity in Simulated Patients

**状态（2026-12-28 17:05）：七个身份奖励都没有达到事先写定的规则，论文改为如实报告现象和干预。** 最后一版（代码里叫 `staged`，文中叫 Intervention 7）在开发集上未过 DA 一条，不跑测试集。稿中红色短横和 `[Pending: …]` 是还没读出的结果，不是预期值。

[论文 PDF](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients.pdf) · [可独立编译的源码包](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients-source.zip) · [LaTeX 主文件](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients.tex) · [目标](../../.agent/GOAL.md) · [本轮实验记录](../experiment/2026-12-28_cross.md) · [引用规则](AGENTS.md)

文件名沿用旧标题，便于对照历史。

**开关**　主文件里的 `\negativetrue` 是现在的稿子。改成 `\negativefalse` 会编译出旧稿，它把最后一版写成本方法，已经作废，不再维护。正文里两种写法用 `\framed{旧}{新}` 或 `\ifnegative` 分开。

**问题**　强化学习让模拟患者会回应医生，却让不同患者说同样的话。

**干预**　七个身份奖励，共用一个训练预算，全部列在附录 B.2。最后一版分两段。

- 第 1–75 步就是 Vanilla GRPO，先学会对医生的话作出反应。
- 第 76–125 步从同一检查点接着训。组内行为有差别时与 Vanilla 完全相同。只有一道题两种医生说法下的 16 条回复全部做对，才按本人后验 s 在每侧内部排序。
- 每批里身份分最多占优势平方和的 15%。
- 后验 s 由冻结的基座模型在 7 张病例卡之间算出，按 token 归一。

**开发集判断**（60 名患者，最后一版减 Vanilla GRPO，百分点）

| 基准 | DA | Joint | 说话方式 | 病例 |
|---|---:|---:|---:|---:|
| 三个 Vanilla 种子的均值 | −5.3 | +4.3 | +7.3 | +4.3 |
| 同种子的 Vanilla | −6.3 | +3.0 | +6.8 | −0.6 |

规则只允许 DA 低 2 个百分点，所以未达标。Joint 的提升主要来自种子 20261207（+5.4），20261208 只有 +0.6。OR 从 13.3% 升到 20.0%。

**主指标**　DA 看反应方向是否正确。Joint 看一条回复能否同时做出预期反应、不违背病例，并让读者认出说话方式和病例。

**已有结果**　均来自 2026-12-21 的 4B 基线，三个种子。

- Vanilla GRPO 的方向一致率从 67.2% 升到 91.5%。
- 控制回复长度后，个性丢失仍在。种子 20261207 的回复与训练前一样长（27.5 和 27.1 个词），换一种说话方式的两条回复仍有 22.7% 完全相同，训练前是 3.0%。
- 跨患者逐字重复率（Copy，测试集 28.7%）主要跟着长度走，不再当作个性的证据。
- 4B 训练中 48.9% 的组八条全对，13.5% 全错，1.7% 同为部分得分。8B 是 52.9%、8.9%、1.5%。
- 24 个开发病例上，同一说话方式的两条回复有 53.5% 完全相同，换一种说话方式仍有 43.9%。训练前分别是 10.2% 和 3.0%。
- 旧方法 Paired GRPO 为 79.4%，现作为基线，详细分析在附录 D。

**待补**　图 4 的早停对照，4B 基线在测试集上的 Joint 和识别率，8B Vanilla 与未训练患者的测试结果，gpt-oss-20b 对识别结果的复核。

**没有做**　8B 的 SFT 和 DPO，最后一版的六个消融（不设门、只换说话方式、只换病例、原始后验、KL、直接相加），"接着训 Vanilla"的对照。后者没有，就分不开身份奖励的代价和从检查点接着训的代价，局限里写明了。8B 与 4B 使用不同的训练评委，只在组内比较。

目前没有人工评分，自动判读不能说明患者的真实反应或临床效益。基线的测试结果在设计这些干预之前已经看过。投稿前仍需[作者核查](submission-checks.md)。

早期 Verification 稿件存档在 [binding](binding/Verification.pdf)，评测目标和打分方式不同。

## 图表和构建

在项目根目录加载 scripts/env.sh，按[12-21 记录](../experiment/2026-12-21_acl.md)检查旧基线的路径。旧基线的脚本遇到缺失数据会报错。读取新实验的脚本在数据缺失时保留红色短横，不用旧结果填补。

主稿的 `\Ours` 在现稿里显示为 Intervention 7，在旧稿里是 Cross-Patient GRPO，`\Paired` 是 Paired GRPO。脚本从这两个宏读取图例名称。

- analysis.cross_tables 直接读各次运行的汇总和识别读数，写表 1（主表，两种写法各一份）和表 3（消融），并按目标文件第 4 节打印判断结果。规则同时对 Vanilla 全部种子和同种子两种基准计算，不依赖 analysis.cross 的 `--ours` 参数。消融表只用种子 20261207。
- analysis.recheck --table 填附录的 gpt-oss-20b 复核表。
- analysis.acl_interchange 从开发集的换说话方式回复生成表 2。
- analysis.cross_curves 画图 4：开发集 DA 对 Joint、说话方式识别和病例识别，比较 Vanilla 的第 50、75、100、125 步与各版身份奖励，同时写干预的开发集表 tables/interventions.tex 和规则判断的差值表 tables/difference.tex。缺的读数不画点，图上用红字写明还缺几个。
- analysis.acl_length 从训练回复和换说话方式的开发集回复生成附录 B.3 的两张表：按长度控制后的相同率（tables/length.tex），以及各版全对组的另一侧、组内长度差（tables/groups.tex）。
- analysis.acl_silent 统计训练中八条回复奖励全相同、因而没有梯度的组，例如 `$OCD_PY -m analysis.acl_silent cross-8b/vanilla-20261207`。正文的 64.0% 是三个 4B 种子的平均，63.2% 来自 8B。
- 附录的打分方式比较表（tables/validity.tex）和版本历史表（tables/history.tex）是手写的，数字来自[本轮实验记录](../experiment/2026-12-28_cross.md)。
- analysis.acl_review 从逐条判读生成逐病例分数并复算共同阈值。
- analysis.acl_tables 生成附录 D 的分行为测试表、种子间标准差、病例筛查、行为分侧数据和配对差值。
- analysis.acl_latex 统一数值表的分组表头、行距与配色。按各列指标方向标出前两名，相同显示值并列，缺值列不排名。
- analysis.acl_figures 核对训练样本与各 GRPO 方法的提示顺序，生成行为对比、学习曲线与训练耗时图。runs/ocd_rsi/cross-4b 的评测齐全后自动加入本方法。
- analysis.acl_prompts 从实验代码生成附录 I、J 的患者与评委模板。用 `$OCD_PY -m analysis.acl_prompts` 更新模板。尖括号标示示例字段，排版调整不会改变训练和评测指令。
- analysis.acl_appendix 生成重采样、改写、跨评委、人设和耗时明细。
- analysis.acl_evidence 生成匿名数值包和 reproduce.py，只覆盖 Paired GRPO 的分析。analysis.acl_bundle 将 PDF、源码包、数值包与校验清单组装为 acl21 目录下的同名 -review.zip。
- figures/src/teaser.tex 和 figures/src/method.tex 是对话示例和流程图的 TikZ 源文件。teaser_two.tex 复用 teaser.tex，去掉本方法那一列，供另一种写法使用。
- make -C docs/paper 重建插图、编译论文、生成最小 LaTeX 源码包，再解压到新目录复编，核对两份 PDF 的正文文本。独立验证现有图表用 bash scripts/package_paper.sh。

临床真实性和人工评委的一致性只能由独立评分支持。匿名问卷及其评分键分开保存在本轮 RAID 的 human 目录。论文源码包不含评分键、患者原始材料或训练权重。
