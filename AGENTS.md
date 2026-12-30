# virtual_patient 工作环境与安全红线

本项目运行在**多人共享的 GPU 服务器**上。只能修改本项目可写范围内的专用环境和文件，只能管理确认属于本次任务的进程。服务器、GPU 和调度器的公共设置禁止修改。

## 实验规则

1. **不能轻易修改 [GOAL.md](.agent/GOAL.md)。** 只有用户明确要求时才改。实验中发现它需要调整，先向用户说明，同意后再改。
2. **按 GOAL.md 做实验。** 开始前先重读一遍，实验设置、对照、指标和执行顺序都照它来。
3. **每次实验都记录在 `docs/experiment/` 下。** 文件名用“日期_主题.md”，写明设置、命令、结果和产物位置，失败的实验也要记。
4. **记得 push 到 GitHub。** 代码、文档和实验记录有更新，就及时 commit 并 push。

## 可写范围

| 用途 | 允许写入的位置 |
|---|---|
| 代码、配置、文档 | 工作区为 `/home/local/PARTNERS/yz646/virtual_clinic/`。患者项目默认只改其中的 `virtual_patient/`。修改同级项目或工作区共用文件须有对应任务授权。 |
| 下载、数据、模型与运行产物 | 统一写入 `/raid/home/CAMCA/yz646/virtual_clinic/`。患者项目使用其下的 `virtual_patient/` 子目录，与医生项目分开存放。 |

上述范围按实际路径判断，包括环境变量展开和符号链接解析后的目标。即使当前账号有写权限，也禁止在这两个根目录之外创建、修改、移动或删除项目文件。

## 运行环境

当前 v6 项目**只能使用项目自己的 patient-rsi 环境**。运行 `bash scripts/setup_envs.sh` 建立或检查环境，详见[环境说明](../docs/environment.md)。

- 环境路径为 `/raid/home/CAMCA/yz646/virtual_clinic/virtual_patient/envs/patient-rsi`。在项目根目录执行 `source scripts/env.sh` 后，使用 `OCD_RUNTIME_ENV` 和 `OCD_PY`。
- [environment.yml](../environment.yml) 和 [requirements-runtime.lock.txt](../requirements-runtime.lock.txt) 定义 Python 3.11、cuda-nvcc 13.0、vLLM 0.22.1、torch 2.11.0、Transformers 5.5.4、PEFT 0.20.0 和 TRL 1.17.1。
- 仅历史实验复核涉及本项目的旧环境 `patient-rsi-sft`。旧版依赖见[历史归档](../docs/archive.md)。当前训练与评测不使用旧环境。
- **禁止使用其他项目或他人的环境。** 包括 `conda-envs/sarl`、`conda-envs/trl`、`conda-envs/doctor`、医生项目 RAID 下的 `envs/`、miniforge base 和系统 Python。禁止以它们为基础建 venv（包括 `--system-site-packages`），也禁止让 `PYTHONPATH`、`LD_PRELOAD`、`CUDA_HOME`、`PATH` 指向它们，或从中导入包、复制 site-packages。只读查看包版本可以，修改不可以。
- **新增或升级依赖**时，修改规格文件和版本锁，再在本项目 RAID 的 `envs/` 下用新前缀重建（`conda env create -p … -f …`），核对后替换旧前缀；不在 base 中安装或修改任何包。构建时设置 `CONDA_PKGS_DIRS`、`PIP_CACHE_DIR` 指向本项目 `cache/`，并设 `CONDA_REGISTER_ENVS=false`（`scripts/setup_envs.sh` 已设置）。本机连不上 conda.anaconda.org，`~/.condarc` 指向的清华镜像极慢，构建时用 `CONDA_CHANNEL_ALIAS=https://repo.prefix.dev`。实际安装清单写入 RAID `envs/<环境名>.freeze.txt`。
- **启动作业前**用 `readlink -f` 核对解释器、`LD_PRELOAD` 和 `CUDA_HOME` 的实际路径。当前任务均应位于 `OCD_RUNTIME_ENV` 下。
- **训练框架。** [统一入口](../patientrsi/train.py)使用 TRL 官方的 `SFTTrainer`、`DPOTrainer` 和 `GRPOTrainer`。两种 GRPO 通过 `rollout_func` 自定义采样和奖励。禁止手写 GRPO/PPO 损失或训练循环，也不使用 verl。
- GPU 作业沿用调度器分配的 `CUDA_VISIBLE_DEVICES`，或在本次作业中显式设置为获分配的设备。显存不足时，调整本作业的批量大小或等待分配资源。

## 数据和 checkpoint 的落盘位置

以下目录均相对于 `/raid/home/CAMCA/yz646/virtual_clinic/virtual_patient/`。

| 目录 | 用途 |
|---|---|
| `data/` | 原始或合成病例、benchmark 划分、交互轨迹、评审标注和 SFT 数据。 |
| `models/`、`checkpoints/` | 下载的模型权重放在 `models/`。训练权重、适配器和恢复状态放在 `checkpoints/<实验名>/<轮次>/`。 |
| `runs/` | 每次运行的日志、评测结果和中间产物。 |
| `downloads/`、`cache/`、`tmp/` | 下载的资料、压缩包、外部仓库，以及工具缓存和临时文件。 |

启动采集、训练或评测前，显式指定数据、输出和缓存的实际路径。旧训练入口的 `CHECKPOINT_ROOT` 默认指向 RAID 上另一个 `virtual_patient/`，`DATASET_DIR` 默认指向源码树。使用该入口时，覆盖 `DATASET_DIR`、`CHECKPOINT_ROOT` 和 `OUTPUT_DIR`，并核对命令行的 `--output_dir` 最终指向本次实验目录。将 `HF_HOME`、`XDG_CACHE_HOME` 和 `TMPDIR` 指向上述 `cache/` 或 `tmp/` 子目录，检查工具是否另设缓存路径。RAID 不可写或空间不足时停止写入，禁止回退到主目录、源码树或系统临时目录。[当前训练入口](../patientrsi/train.py)

## 安全红线

1. **公共设置。** 禁止使用 `sudo`、安装系统包、修改共享 Conda 环境、系统 Python、CUDA、驱动、系统服务或调度器配置。禁止重置 GPU 或修改整卡的功耗上限、计算模式等共享设置。环境变量只在本次作业中设置，禁止改动 shell 启动文件。
2. **进程与作业。** 停止或重启前，须用项目启动记录中的 PID 或调度器作业 ID 核对归属。同一用户名下也可能有其他任务。归属不明时保持原状。禁止暂停、终止、重启他人进程或取消他人作业，也禁止按进程名、GPU 编号或端口批量清理。
3. **他人的文件。** 禁止查看他人的私有数据或凭据，以及修改、移动、删除他人文件或改变其权限。
4. **覆盖与清理。** 新实验和每轮 RSI 使用独立输出目录。覆盖已有 checkpoint、删除数据或递归清理前，先列出具体目标、核对实际路径与归属，并取得用户对该范围的明确授权。禁止对工作区根目录、RAID 根目录或共享目录执行批量删除、递归改权。
5. **患者数据与密钥。** 真实患者文本、可识别信息、API 密钥和 `.env` 禁止提交 Git 或写入公开日志。向外部服务发送真实患者材料前，需有对该材料及目的地的明确授权。
