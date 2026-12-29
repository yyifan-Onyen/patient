# Virtual Patient

**2026-12-29 · 当前论文**　强化学习会不会抹掉模拟患者的个人说话方式，怎么保住：[论文与状态](docs/paper/README.md) · [实验记录](docs/experiment/2026-12-28_cross.md)。标签 `paper-2026-12-28` 已过时，以 main 为准。

**已暂停**　[同一句复述下的确认与纠正](docs/experiment/binding/README.md) · [ACL 工作稿](docs/paper/binding/Verification.pdf) · [LaTeX](docs/paper/binding/paper.tex) · [公开日记实验](docs/experiment/binding/multisource.md)

交叉两份经历和两种复述。患者要在该确认时确认，在该反驳时给出自己的事实。当前稿将开发诊断、正式测试和公开合成数据的独立研究分开报告。以下是旧任务及其复现入口。

## Learning Behavioral Responsiveness in LLM-Based Virtual Patients

固定病例和历史，只改医生的下一句话，患者会不会改变披露、澄清或纠错行为？Paired GRPO 在同一对医生话轮的两侧分别采样，把两组回复之间的行为差异转成每条回复的训练奖励。OCD-Bench v6 用六类方向性假设和同义改写对照测量这一能力。所有病例、历史和候选回复均为合成数据。

[本轮实验记录](docs/experiment/2026-12-21_acl.md) · [论文](docs/paper/README.md) · [历史记录](docs/experiment/README.md) · [环境](docs/environment.md)

**2026-12-21 结果**　[匿名稿 PDF](docs/paper/Learning-Behavioral-Responsiveness-in-LLM-Based-Virtual-Patients.pdf) 与[投稿前核查](docs/paper/submission-checks.md)已更新。240 个独立测试病例上，Paired GRPO 的 DA 为 79.37% ± 9.32 个百分点，低于 Vanilla GRPO 的 91.54% ± 2.31，高于 DPO 的 71.38% ± 0.09。三种子结果揭示训练波动，单种子消融只用于诊断。未获得独立人工盲评分数，不能据此判断临床真实性。

**[OCD-Bench v6 完整数据和读取示例](data/bench-v6/)** · 700 个合成病例，11,700 对医生话轮，含训练、开发、测试划分和训练筛选表。

## 研究入口

| 文件 | 作用 |
|---|---|
| [configs/acl.yaml](configs/acl.yaml) | 继承 v6 数据划分、模型和路径，定义三个训练种子、资源和预算 |
| [patientrsi/train.py](patientrsi/train.py) | 统一调用 TRL 的 SFTTrainer、DPOTrainer 和 GRPOTrainer |
| [patientrsi/prepare.py](patientrsi/prepare.py) | 从冻结基座的 32,000 条回复独立构造偏好数据 |
| [patientrsi/online.py](patientrsi/online.py) | 两种在线方法和固定预算消融的采样、奖励、分组 |
| [ocd_bench/](ocd_bench/) | 合成病例、医生做法、输入筛查和行为指标 |
| [patientrsi/evaluate.py](patientrsi/evaluate.py) | 训练权重身份、开发集选模锁定、独立测试和人设干预 |
| [patientrsi/readout.py](patientrsi/readout.py) | 训练评委、测试评委与分支内的病例一致性抽查 |
| [analysis/acl_stats.py](analysis/acl_stats.py) | 逐患者置信区间、共同阈值、改写与重复文本分析 |
| [analysis/reproduce_acl.py](analysis/reproduce_acl.py) | 仅用 NumPy 从匿名行为值、计数和风格特征复算正文三张表、配对统计、六类分支差异及人设识别率 |
| [analysis/acl_human.py](analysis/acl_human.py) | 三份离线匿名评审包与真实评分回收后的有序一致性计算 |
| [docs/paper/](docs/paper/) | ACL 匿名稿、图表源码和离线复编说明 |

## 运行

从本目录执行。SFT、DPO、Vanilla GRPO 和 Paired GRPO 统一使用 `patient-rsi` 环境中的 TRL。首次运行前按[环境说明](docs/environment.md)检查路径并执行 `bash scripts/setup_envs.sh`。实验数据、缓存、权重和日志写入本项目 RAID。运行目录与复现实验步骤见[本轮记录](docs/experiment/2026-12-21_acl.md)。

```bash
source scripts/env.sh
export CUDA_HOME="$OCD_RUNTIME_ENV" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6"
export PATH="$OCD_RUNTIME_ENV/bin:/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
export CUDA_VISIBLE_DEVICES=""
readlink -f "$OCD_PY" "$LD_PRELOAD" "$CUDA_HOME"
bash scripts/check.sh
"$OCD_PY" -m analysis.acl_status
bash scripts/acl.sh cpu --help
```

训练和评测只用物理卡 4、5、6、7。多用户环境中不得中止其他人的进程。在复用训练评委的任务全部完成之前请保留该进程。新实验在 configs/acl.yaml 指定独立 run，避免覆盖已有数据。

[legacy/v5/](legacy/v5/) 保留历史配置与旧方法供复核。v5 开发集和本轮 v6 的结果不可混用。模型权重、真实访谈及其衍生数据、第三方参考书和论文原件均未随仓库发布。
