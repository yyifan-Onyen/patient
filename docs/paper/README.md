# Virtual Patient 论文

**2026-12-28 · 当前研究**　[When Should a Simulated Patient Disagree?](binding/Verification.pdf) · [主文件](binding/paper.tex) · [实验说明与复现](../experiment/binding/README.md)

以下为旧版 v6 论文。两个任务的评测目标及打分方式不同。

## Learning Behavioral Responsiveness in LLM-Based Virtual Patients

[论文 PDF](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients.pdf) · [可独立编译的源码包](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients-source.zip) · [LaTeX 主文件](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients.tex) · [本轮实验记录](../experiment/2026-12-21_acl.md) · [引用规则](AGENTS.md)

正文、表格和图例统一使用 **Paired GRPO**，单提示基线为 **Vanilla GRPO**。制图和数值复现脚本从主稿的 `\Ours` 宏读取方法名。PDF 与源码包沿用主稿文件名。

本轮使用 OCD-Bench v6、每侧八条回复、每步 256 条、每个方法 125 步。原稿和旧实验资料保存在本项目 RAID 的 archive/before-acl21 及历史记录中。

2026-12-21 纽约时间完成匿名稿构建。正文第 1–8 页，局限性与伦理说明从第 9 页开始。全文 25 页。表 1 为三种子独立测试，表 2 为同一开发种子下初版、修订版和六项单因素消融，表 3 区分重复采样与同义改写。第 18 页列出八种方法在六类行为上的分支均值、差值及三类二元行为的病例分布。第 20 页给出逐种子计数，第 21 页比较人设识别率，两例分支对话见第 22 页。附录 J 为拟用的盲评量表，目前没有人工评分。投稿前仍需[作者核查](submission-checks.md)。

主表 DA 的最高值来自 Vanilla GRPO。Paired GRPO 相对它的差为 −12.17 个百分点，患者配对的 95% 区间为 [−12.85, −11.48]。相对 DPO 的差为 +7.99 点，[+7.06, +8.91]。这些区间以已训练的模型为条件。不能从自动判读推断患者真实反应或临床效益。

本轮 RAID 运行目录下的 `Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients-evidence.zip` 含独立复算脚本和四份匿名数据。解压后用项目 Python 执行 `reproduce.py`，只需 NumPy。脚本复算正文三张表、患者配对区间、附录表 14–16、表 19 的分种子行为计数和表 23 的留一病例风格识别率。读数和特征可以复算汇总，不足以验证每条判读或替代人工评分。完整实验与路径见[记录](../experiment/2026-12-21_acl.md)。该包与论文源码包分开，均不含盲评答案键。

## 图表和构建

在项目根目录加载 scripts/env.sh，按[记录](../experiment/2026-12-21_acl.md)检查路径。训练和评分产物齐全后运行分析脚本。脚本对缺失数据报错，不用同名旧实验填补空白。

- analysis.acl_review 从逐条判读生成逐病例分数并复算共同阈值。
- analysis.acl_tables 生成主表、种子间标准差、病例筛查、行为分侧数据和配对差值。
- analysis.acl_latex 统一数值表的分组表头、行距与配色。主表按各列指标方向标出前两名，相同显示值并列，缺值列不排名。
- analysis.acl_figures 核对训练样本与两种 GRPO 的提示顺序，生成行为对比、学习曲线与训练耗时图。
- analysis.acl_prompts 从实验代码生成附录 H、I 的患者与评委模板。用 `$OCD_PY -m analysis.acl_prompts` 更新模板。尖括号标示示例字段，排版调整不会改变训练和评测指令。
- analysis.acl_appendix 生成重采样、改写、跨评委、人设和耗时明细。
- analysis.acl_bundle 将 PDF、源码包、匿名数值包与校验清单组装为本轮 RAID 下的同名 -review.zip。
- figures/src/teaser.tex 和 figures/src/method.tex 是对话示例和流程图的 TikZ 源文件。
- make -C docs/paper 重建插图、编译论文、生成最小 LaTeX 源码包，再解压到新目录复编，核对两份 PDF 的正文文本。独立验证现有图表用 bash scripts/package_paper.sh。

临床真实性和人工评委的一致性只能由独立评分支持。匿名问卷及其评分键分开保存在本轮 RAID 的 human 目录。论文源码包不含评分键、患者原始材料或训练权重。
