# Virtual Patient

让模拟患者随医生的说话方式改变反应，同时保留每位患者自己的说话方式。

**当前研究**　Reaction GRPO：[计划](.agent/GOAL.md) · [实验记录](docs/experiment/2026-12-30_reaction.md) · [论文](docs/paper/README.md) · [数据 OCD-Bench v6](data/bench-v6/README.md) · [环境](docs/environment.md)

所有病例、历史和回复都是合成数据，还没有真人核对。

## 代码

| 位置 | 作用 |
|---|---|
| [configs/reaction.yaml](configs/reaction.yaml) | 主实验设置。`reaction4.yaml`、`reaction8.yaml` 只加规模相关的项 |
| [patientrsi/rewards.py](patientrsi/rewards.py) | 反应奖励、身份奖励和优势，纯函数 |
| [patientrsi/judge.py](patientrsi/judge.py) | 评委：读行为，查病例 |
| [patientrsi/speaker.py](patientrsi/speaker.py) | 身份分：冻结策略下本人的后验概率 |
| [patientrsi/similarity.py](patientrsi/similarity.py) | Vanilla GRPO 的相似度奖励 |
| [patientrsi/train.py](patientrsi/train.py) | 训练入口，所有方法都用 verl |
| [patientrsi/preference.py](patientrsi/preference.py) | DPO：verl 的 SFT 训练器换成 DPO 损失 |
| [patientrsi/plugin.py](patientrsi/plugin.py) | verl 加载的部分：奖励管理器、身份优势，SFT 和 DPO 的数据 |
| [patientrsi/server.py](patientrsi/server.py) | 训练时的评委和未训练策略，各是一个 vLLM 服务 |
| [patientrsi/merge.py](patientrsi/merge.py) | 合并两份 LoRA 更新 |
| [patientrsi/evaluate.py](patientrsi/evaluate.py) | 采样和评委读数 |
| [analysis/](analysis/) | 指标、表和图 |
| [ocd_bench/](ocd_bench/) | 数据、行为定义和推理 |
| [docs/experiment/](docs/experiment/README.md) | 全部实验记录，包括失败和停止的 |
| [legacy/](legacy/) | 以前的论文稿。旧代码在标签里，见[归档说明](docs/experiment/archive.md) |

## 运行

```bash
bash scripts/check.sh                                        # 格式、静态检查和测试，不用 GPU
bash scripts/patient.sh 4b 4 validate qwen3_4b               # 检验评委
bash scripts/patient.sh 4b 4 preferences                     # DPO 的偏好对
bash scripts/patient.sh 4b 4 train reaction
bash scripts/patient.sh 4b 4 train identity
bash scripts/patient.sh 4b cpu merge merged-20261207         # Reaction GRPO
bash scripts/patient.sh 4b 4 generate merged-20261207        # 测试集采样，三个评测种子
bash scripts/patient.sh 4b 4 read merged-20261207            # gpt-oss-20b 读数
```

第一个参数是规模（`4b` 或 `8b`），第二个是显卡。只用物理卡 4、5、6、7。多个任务写进一个文件，用 [scripts/lane.sh](scripts/lane.sh) 排队。命令前加 `bash scripts/room.sh {gpu} 66 &&`，会等到这张卡空出 66 GiB 再开始。8B 训练存盘时要用约 62 GiB。模型权重和运行产物在 RAID 上，不随仓库发布。
