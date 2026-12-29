# 论文投稿前核查

本文档给作者使用，不放入匿名论文源码包。对照 [ARR 征稿说明](https://aclrollingreview.org/cfp)、[投稿清单](https://aclrollingreview.org/authorchecklist)、[Responsible NLP Research Checklist](https://aclrollingreview.org/responsibleNLPresearch/) 和 [ACL 出版伦理政策](https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics)。以下是填表依据，未代表作者提交或签署。

## 稿件及证据

| 核查内容 | 稿件内依据 | 仍需注意 |
|---|---|---|
| 贡献和适用范围 | 摘要、引言、结论、Limitations | 单轮、英语、合成病例。DA 衡量假设方向与模型反应的一致程度，不能推导真实患者的行为概率或治疗效果。 |
| 伦理和可能风险 | Ethical Considerations | 有些医生话轮刻意表达评判或复述错误。不得将其当作推荐沟通方式。 |
| 既有模型和工具 | Experiments、Optimization and Accounting | 4B、8B、14B 的本地模型卡均标为 Apache-2.0。代码环境版本和权重修订号已记录。发布前由作者复核派生资产和再分发范围。 |
| 数据来源及筛选 | OCD-Bench、Practice Specification and Screening | 记录合成工具、病例数量、划分、审核失败率、敏感性分析。开发集承担方法迭代和额外诊断，独立测试只检验冻结后的主方法。 |
| 计算、随机性和统计 | Experiments、Optimization and Accounting、Behavior by Branch and Sensitivity | 训练总量、硬件、微批量、种子、更新、各阶段耗时、评委、抽样和统计单位。患者配对区间以已训练的策略为条件。 |
| 评测质量 | Reader Validation、Speaking Style and Human Evaluation | 读取测试 B 为人工构造标签的样例集。8B 和 14B 的一致性、同一评委的多问题复核、人设分类准确率都不能充当人类评委的一致性。 |
| AI 辅助 | Ethical Considerations 和本轮实验记录 | 在清单 E 项如实披露生成数据、评测、代码、方法修订、分析、制图和撰稿。作者需核查所有新想法及其文献归属、文本、代码和署名，定稿时按要求补致谢。 |

## 需要作者确认的事项

1. 历史实验记录提及使用受限会谈做本地八词重叠筛查。核实当时的机构授权、审批或豁免记录及后续发表范围。当前训练、评估和例子为合成内容。本轮未读取受限会谈。文稿未声称已有伦理批准。
2. 只有在落实适用的研究程序、知情同意和独立评分后，才可填报评委人数、资质、招募与补偿、实际评分和一致性。问卷文件本身不能证明已完成评审。若无真人评审，不得填入推测数据。
3. 作者核查相关工作、独立贡献、既往或并行投稿的重叠、匿名附件、作者列表及审稿服务信息。附录和表格不应包含可识别作者的路径、账户名或仓库链接。勿上传本地实验记录或包含盲评方法映射的私有目录。
4. 伦理部分有两句像内部备忘，只有作者能定稿：“Institutional authorization for the prior use of restricted material requires confirmation before release.” 需按第 1 条的核实结果改写；AI 使用部分的 “These contributions require independent author review ... before submission.” 在作者复核完成后改成已完成的表述。两句目前原样保留，没有改成“已批准”。
5. 题目：写定的规则是“新种子全部丢失声音时，作者可以把 Can Erode 改成 Erodes”。12-28 23:53 新种子 5/5、总共 9/9 全丢，条件满足，由作者决定。
6. “Vanilla GRPO” 是否改名、是否算作本文方法，由作者决定。
7. 使用最终版本核对 OpenReview 表单问题、对应章节、页数及附件。自动化验证不能保证论文被接收。

## 机器可复核的检查

**稿件（2026-12-29 08:14 构建）**：47 页，ACL 匿名审稿样式。结论在第 8 页，Limitations 从第 9 页开始。六幅正文图在第 2、5、6、6、8、8 页，主表在第 7 页。源码包 118 个文件，解包后独立编译，提取的全文与主稿相同；没有悬空引用、缺字或排版溢出，53 个字体均嵌入。正文、附录、PDF 元数据和源码包里没有作者的账户名、路径或仓库链接。54 条参考文献已按编号和 arXiv、Crossref 比对标题、作者与年份（LoRA 和 TRL 两条没有这类编号，未比对）。

**数字**：12-29 08:10 把正文和附录 B、C、D 的数字与表、日志和原始读数全面核对过一遍，改了 5 处错误（见实验日志同一时间）；附录 A 和 E 到 H 只与各自的表核对。会写表的脚本全部重跑过，结果与提交的表一致。

**重跑**：在 virtual_patient 下加载项目环境。

- `bash scripts/check.sh`：代码检查和测试。
- `bash scripts/acl_report.sh late`：从存盘的回复、判读和训练记录重算图表。
- `bash scripts/package_paper.sh`：从源码包独立复编，校验标题、引用、排版溢出，以及正文图表都在前 8 页。

**还没有的**：没有任何人工评分，Limitations 第一条已写明；8B 的 SFT 和 DPO 目前各只有一个种子，主表用 † 标出。
