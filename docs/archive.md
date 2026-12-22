# 历史代码与稿件

当前研究的入口见[项目首页](../README.md)和[实验索引](experiment/README.md)。

## 2026-12-21 旧训练环境

v6 统一使用 TRL。[旧环境规格](../legacy/v5/environment-sft.yml)和[依赖锁](../legacy/v5/requirements-sft.lock.txt)随 v5 脚本保留，供复核历史实验。旧版使用的 [LlamaFactory 代码版本](https://github.com/hiyouga/LlamaFactory/tree/97b32d3133b501432141a82949d5c7bc4d94f23a) 和当时的说明已移至项目私有 RAID 的 `archive/llamafactory-20261221/`，工作树文件可用该目录的 `checkout.sha256` 核验。旧环境和私有训练数据仍保存在原处。

## 2026-12-14 早期代码与稿件

2026 年 12 月 14 日从工作目录移出的文件保存在本项目的私有 RAID。归档根目录为 `/raid/home/CAMCA/yz646/virtual_clinic/virtual_patient/archive/worktree-cleanup-20261214`。相对路径与归档前一致。

| 归档内路径 | 内容 |
|---|---|
| `files/legacy/` | 12 月 7 日重构前的研究代码。旧实验依赖关系见该目录下的 README.md |
| `files/docs/experiment/` | 10 月至 12 月 2 日的十份实验记录 |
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
