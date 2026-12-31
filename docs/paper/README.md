# Virtual Patient 论文

## Reaction GRPO: Training Simulated Patients to React to Clinicians in Their Own Voice

[LaTeX 主文件](Reaction-GRPO.tex) · [目标](../../.agent/GOAL.md) · [实验记录](../experiment/2026-12-30_reaction.md) · [引用规则](AGENTS.md) · [投稿前核查](submission-checks.md)

**状态（2026-12-31）**　方法、基准、实验设置、局限、附录和两张图已完成，4B 结果已写。摘要、结论和 8B 结果等测试读数。上一版论文（Responsive but Interchangeable）在 [legacy/v6/docs/paper](../../legacy/v6/docs/paper)。

## 数字和图表从哪里来

正文不手写结果数字。`\val{4b}{merged}{DA}` 取均值，`\gap{4b}{merged}{reaction}{DA}` 取差值和区间，`\size` 取差值的绝对值，没有读数时显示红色短横。

| 命令（在项目根目录） | 写什么 |
|---|---|
| `bash scripts/run.sh analysis.results` | 打印所有策略的读数，不写文件 |
| `bash scripts/run.sh analysis.tables` | `tables/` 下所有结果表和 `values.tex` |
| `bash scripts/run.sh analysis.prompts` | 附录里评委的问法，直接取自代码 |
| `bash scripts/run.sh analysis.figures` | `figures/src/data.tex`，即两张图里的引文和数字。例子按事先写明的规则选取 |
| `bash scripts/draw_figures.sh` | teaser 和方法图 |
| `bash scripts/package_paper.sh` | 编译 PDF，打包源码并独立复编，检查页数和引用 |

`tables/practices.tex` 和 `tables/specification.tex` 是手写的。

最终方法若改成只用身份奖励，把 `analysis/figures.py` 的 `OURS` 改为 `"identity"`，把 `figures/src/method.tex` 的 `\mergedtrue` 改为 `\mergedfalse`，重跑上面两条命令。图和文字的做法见 [ACL oral 笔记](../oral-papers.md)。

## 写作时要守住的边界

- 所有测量都是自动的，没有人工评分。
- 4B 当评委在新事实、担忧和病例错误上没有到 0.90，正文和附录都要写。
- gpt-oss-20b 认说话方式的能力有限：未训练 4B 在测试集上只有 33.7%，随机猜是 25%。结论要同时看 Classifier。
- Joint 和病例识别受回复长度影响，不用它们单独说明说话方式。
- 合并权重来自上一轮 4B 实验的开发集，不能写成在本轮选出。
- Reaction GRPO 用的回复是其他方法的两倍，局限里要写明。
- 区间只覆盖患者的抽样，不覆盖训练种子。
