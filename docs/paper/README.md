# Learning Behavioral Responsiveness in LLM-Based Virtual Patients

[论文 PDF](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients.pdf) · [可独立编译的源码包](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients-source.zip) · [LaTeX 主文件](Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients.tex) · [本轮实验记录](../experiment/2026-12-21_acl.md) · [引用规则](AGENTS.md)

正文、表格和图例统一使用 **Paired GRPO**，单提示基线为 **Vanilla GRPO**。制图和数值复现脚本从主稿的 `\Ours` 宏读取方法名。PDF 与源码包沿用主稿文件名。

本轮使用 OCD-Bench v6、每侧八条回复、每步 256 条、每个方法 125 步。原稿和旧实验资料保存在本项目 RAID 的 archive/before-acl21 及历史记录中。

12 月 21 日的排版预览已包含三种子主结果。表 2 和表 22 标有 preview 时，仍有消融评测或计时未完成。待本轮数据齐全后，`bash scripts/acl_report.sh variants` 会重新计算并替换这两张表，随后用 `make -C docs/paper` 更新 PDF 和源码包。

## 图表和构建

在项目根目录加载 scripts/env.sh，按[记录](../experiment/2026-12-21_acl.md)检查路径。训练和评分产物齐全后运行分析脚本。脚本对缺失数据报错，不用同名旧实验填补空白。

- analysis.acl_review 从逐条判读生成逐病例分数并复算共同阈值。
- analysis.acl_tables 生成主表、种子间标准差、病例筛查、行为分侧数据和配对差值。
- analysis.acl_latex 统一数值表的分组表头、行距与配色。主表按各列指标方向标出前两名，相同显示值并列，缺值列不排名。
- analysis.acl_figures 核对训练样本与两种 GRPO 的提示顺序，生成行为对比、学习曲线与训练耗时图。
- analysis.acl_prompts 从实验代码生成附录 H、I 的患者与评委模板。用 `$OCD_PY -m analysis.acl_prompts` 更新模板。尖括号标示示例字段，排版调整不会改变训练和评测指令。
- analysis.acl_appendix 生成重采样、改写、跨评委、人设和耗时明细。
- figures/src/teaser.tex 和 figures/src/method.tex 是对话示例和流程图的 TikZ 源文件。
- make -C docs/paper 重建插图、编译论文、生成最小 LaTeX 源码包，再解压到新目录复编，核对两份 PDF 的正文文本。独立验证现有图表用 bash scripts/package_paper.sh。

临床真实性和人工评委的一致性只能由独立评分支持。匿名问卷及其评分键分开保存在本轮 RAID 的 human 目录。论文源码包不含评分键、患者原始材料或训练权重。
