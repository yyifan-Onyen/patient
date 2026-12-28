# Virtual Patient 论文

## Responsive but Interchangeable: Keeping Simulated Patients Distinct under Reinforcement Learning

**状态（2026-12-28）：草稿，本方法的结果待补。** Cross-Patient GRPO 还没有任何训练后的评测数字。稿中红色短横和 `[Pending: …]` 都是尚不存在的结果，不是预期值。

[论文 PDF](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients.pdf) · [可独立编译的源码包](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients-source.zip) · [LaTeX 主文件](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients.tex) · [目标](../../.agent/GOAL.md) · [本轮实验记录](../experiment/2026-12-28_cross.md) · [引用规则](AGENTS.md)

文件名沿用旧标题，便于对照历史。

**两种写法，一个开关**　主文件里的 `\negativefalse` 是当前默认稿，把最后一版写成本方法，结果待补。如果开发集规则没有达到，把这一行改成 `\negativetrue`，标题、摘要、贡献、方法标题、结论和局限就换成"七个干预都没有达到事先写定的规则"的写法，方法名改称 Intervention 7，主表只留有测试结果的行，消融表换成干预的开发集表。规则没有判定之前不要切换，因为那一稿直接写了"都没有达到"。正文里两种写法用 `\framed{默认}{另一种}` 或 `\ifnegative` 分开。

**问题**　强化学习让模拟患者会回应医生，却让不同患者说同样的话。

**方法**　Cross-Patient GRPO 分两段，总预算不变。

- 第 1–75 步就是 Vanilla GRPO，先学会对医生的话作出反应。
- 第 76–125 步从同一检查点接着训。组内行为有差别时与 Vanilla 完全相同。只有一道题两种医生说法下的 16 条回复全部做对，才按本人后验 s 在每侧内部排序。
- 每批里身份分最多占优势平方和的 15%。
- 后验 s 由冻结的基座模型在 7 张病例卡之间算出，按 token 归一。

这是第七个版本，前六版见附录 B.2 的表。方法在代码里叫 `staged`。

**主指标**　DA 看反应方向是否正确。Joint 看一条回复能否同时做出预期反应、不违背病例，并让读者认出说话方式和病例。

**已有结果**　均来自 2026-12-21 的 4B 基线，三个种子。

- Vanilla GRPO 的方向一致率从 67.2% 升到 91.5%。
- 控制回复长度后，个性丢失仍在。种子 20261207 的回复与训练前一样长（27.5 和 27.1 个词），换一种说话方式的两条回复仍有 22.7% 完全相同，训练前是 3.0%。
- 跨患者逐字重复率（Copy，测试集 28.7%）主要跟着长度走，不再当作个性的证据。
- 4B 训练中 48.9% 的组八条全对，13.5% 全错，1.7% 同为部分得分。8B 是 52.9%、8.9%、1.5%。
- 24 个开发病例上，同一说话方式的两条回复有 53.5% 完全相同，换一种说话方式仍有 43.9%。训练前分别是 10.2% 和 3.0%。
- 旧方法 Paired GRPO 为 79.4%，现作为基线，详细分析在附录 D。

**待补**　开发集规则的判定，本方法在 4B 和 8B 上的全部结果，8B 的 SFT、DPO 和 Vanilla GRPO，所有模型的 Joint、说话方式与病例识别率，7 行消融与对照，gpt-oss-20b 对识别结果的复核，图 1、图 3 中本方法的部分，图 4 的早停对照。8B 与 4B 使用不同的训练评委，只在组内比较。

目前没有人工评分，自动判读不能说明患者的真实反应或临床效益。基线的测试结果在设计本方法之前已经看过。投稿前仍需[作者核查](submission-checks.md)。

早期 Verification 稿件存档在 [binding](binding/Verification.pdf)，评测目标和打分方式不同。

## 图表和构建

在项目根目录加载 scripts/env.sh，按[12-21 记录](../experiment/2026-12-21_acl.md)检查旧基线的路径。旧基线的脚本遇到缺失数据会报错。读取新实验的脚本在数据缺失时保留红色短横，不用旧结果填补。

主稿的 `\Ours` 是 Cross-Patient GRPO，`\Paired` 是 Paired GRPO。脚本从这两个宏读取图例名称。

- analysis.cross_tables 直接读各次运行的汇总和识别读数，写表 1（主表，两种写法各一份）和表 3（消融），并按目标文件第 4 节打印判断结果。规则同时对 Vanilla 全部种子和同种子两种基准计算，不依赖 analysis.cross 的 `--ours` 参数。消融表只用种子 20261207。
- analysis.recheck --table 填附录的 gpt-oss-20b 复核表。
- analysis.acl_interchange 从开发集的换说话方式回复生成表 2。
- analysis.cross_curves 画图 4：开发集 DA 对 Joint、说话方式识别和病例识别，比较 Vanilla 的第 50、75、100、125 步与各版身份奖励，同时写干预的开发集表 tables/interventions.tex。缺的读数不画点，图上用红字写明还缺几个。
- analysis.acl_length 从训练回复和换说话方式的开发集回复生成附录 B.3 的两张表：按长度控制后的相同率（tables/length.tex），以及各版全对组的另一侧、组内长度差（tables/groups.tex）。`staged` 满 50 步后重跑，会填上第 7 版的两行。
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
