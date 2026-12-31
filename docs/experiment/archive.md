# 历史代码与稿件

当前研究的入口见[项目首页](../../README.md)和[实验索引](README.md)。

## 2026-12-31 移出当前分支的代码

旧研究的代码只保留在标签 [`archive/pre-cleanup-2026-12-31`](https://github.com/yyifan-Onyen/patient/tree/archive/pre-cleanup-2026-12-31) 里。旧实验记录中的命令和代码链接都以它为准。取出来用：

```bash
git worktree add ../patient-archive archive/pre-cleanup-2026-12-31   # 在另一个目录检出，不影响当前代码
cd ../patient-archive && rm -r analysis patientrsi                   # 标签里的新版同名目录会盖住旧版
export OCD_ENV=patient-rsi && source scripts/env.sh                  # 旧代码用 TRL 环境
cd legacy/v6 && export PYTHONPATH="$PWD:$OCD_REPO"
export R="$OCD_RAID" OUT="$OCD_RAID/runs/bind27" PY="$OCD_PY"        # 只有 binding/ 需要这一行
```

2026-12-31 按这几步在 CPU 上试过：`python -m binding.aside_score test` 通过，测试结果见[清理记录](2026-12-31_cleanup.md)。

| 标签内路径 | 内容 | 对应记录 |
|---|---|---|
| `legacy/v5/` | 12-07 至 12-14 的训练、配置和脚本，旧环境规格 | [12-07](2026-12-07_ocd_rsi.md)、[12-12](2026-12-12_counterfactual.md)、12-14 各篇 |
| `legacy/v6/{patientrsi,analysis,configs,scripts,tests}` | 12-21 至 12-30 01:00 的研究。方法名 `vanilla` 即现在的 `reaction`，`balanced` 即 `identity`，`sum50_75` 即 `merged` | [12-21](2026-12-21_acl.md)、[12-28](2026-12-28_cross.md) |
| `legacy/v6/binding/` | 四格核对研究 | [binding](binding/README.md) |
| `ocd_bench/{annotation,counterfactual,downstream,evaluate,hread,likert,report}.py` 及其测试和配置 | 12-07 至 12-14 的开发集评测、盲评和下游实验 | [12-07](2026-12-07_ocd_rsi.md)、[12-14](2026-12-14_free_generation.md) |

旧论文稿没有删，仍在 [legacy/](../../legacy)。更早的标签 `paper-2026-12-28` 和 `archive/pre-cross-2026-12-28` 是当时的快照。

## 2026-12-21 旧训练环境

v6 统一使用 TRL。旧环境规格 `legacy/v5/environment-sft.yml` 和依赖锁 `legacy/v5/requirements-sft.lock.txt` 在上面的标签里，供复核历史实验。旧版使用的 [LlamaFactory 代码版本](https://github.com/hiyouga/LlamaFactory/tree/97b32d3133b501432141a82949d5c7bc4d94f23a) 和当时的说明已移至项目私有 RAID 的 `archive/llamafactory-20261221/`，工作树文件可用该目录的 `checkout.sha256` 核验。旧环境和私有训练数据仍保存在原处。

## 2026-12-14 早期代码与稿件

2026 年 12 月 14 日从工作目录移出的文件保存在本项目的私有 RAID。归档根目录为 `/raid/home/CAMCA/yz646/virtual_clinic/virtual_patient/archive/worktree-cleanup-20261214`。相对路径与归档前一致。

| 归档内路径 | 内容 |
|---|---|
| `files/legacy/` | 12 月 7 日重构前的研究代码。旧实验依赖关系见该目录下的 README.md |
| `files/docs/experiment/` | 10 月至 12 月 5 日的十份实验记录，[汇总](2026-10-07_early.md) |
| `files/docs/paper/archive/` | 早期版本、旧图表、12 月 12 日稿与自由生成实验前的稿件 |
| `files/docs/paper/` 下其他文件 | 当前论文及其图表生成脚本已不再引用的章节、表格、图片和原稿方案 |
| `before/` | 清理前的索引、说明、构建入口及完整的 126 条文献库 |
| `manifest.json` 和 `checksums.sha256` | 本轮迁移的 722 个文件的路径、分类、大小和摘要，包含 Python 缓存和编译日志 |

核验文件完整性可在项目根目录运行下列命令。

```bash
source scripts/env.sh
archive="$OCD_RAID/archive/worktree-cleanup-20261214"
(cd "$archive" && sha256sum --quiet --check checksums.sha256)
```

如需查阅旧版，可以在归档目录直接阅读。恢复单个旧文件时，从 `files/` 依原相对路径复制，避免覆盖当前文件。历史归档未纳入凭据、访谈、训练数据、权重或正在运行的任务。早期记录中的路径和设备编号反映当时环境。
