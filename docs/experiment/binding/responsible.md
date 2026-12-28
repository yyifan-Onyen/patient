# 负责任研究核对记录

2026-12-28。根据 [ARR 责任研究问题](https://aclrollingreview.org/responsibleNLPresearch/) 与 [作者自查](https://aclrollingreview.org/authorchecklist) 核对本轮英文事实验证稿。此表仅供内部研究复核，不表示已向会议提交、分发材料或完成伦理审查。

| 问题 | 稿件位置及核对结论 |
|---|---|
| A1 局限 | Limitations 说明结构化病例、有限回答格式、口语变体和合成分布的边界。 |
| A2 风险 | Ethical considerations 和行为副作用表。误拒真话、编造、越过明确拒绝和误将训练信号当作可接受度需独立审查。 |
| B1 来源 | 正文、参考文献、Sources and limits of the checks 和公开基准附录。辅助模型给出模型卡。病例源于项目早先的虚构资料。 |
| B2 许可 | 模型许可、未授予新材料公开许可，外部数据各自条款及修改方式在材料和相应任务附录说明。 |
| B3 预期用途 | 仅在本地做回忆、验证、训练及评测方法研究。公开数据用来检验推断和记录表示。无临床应用、私人资料再利用或第三方权重分发。正式发行前需另核对使用条款与归属。 |
| B4 隐私与冒犯性内容 | 附录 Screening and use 以及公开任务 Source and terms。自动筛查和单个生成片段的遮盖详见下方。没有依据这一检查推断绝对安全。 |
| B5 资料说明 | 英语合成题、对话替换逻辑、机器撰写及筛选、仅保留机器能判读的部分叙述。人物卡不代表真人或人口分布。公开任务不涉及临床互动。 |
| B6 统计 | 32 张试点、256 张拟合、112 张调试、60 张开发、240 张测试卡。开发和测试每人四组，其他每人一组。多种变形可能复用同一人。对话迁移由 60、240 留下 43、157 组。 |
| C1 计算量 | Hardware and token use。输入、生成、每法训练时间和内存，区分共享调查与数据重复计费。扩展实验与整个联合运行占用口径应另报。 |
| C2 设置 | Experimental protocol，等预算训练、超参数、控制项、采样和诊断附录。不能跳过普通预算的对照。 |
| C3 统计 | 每格 8 次，先按四格相乘再对组和试验取均值。按人物卡而非单回复重抽，三次配对试验和全套风险约束分别报告。 |
| C4 软件 | 复算与材料附录列出基座、软件版本和独立 PPO 实现来源。离线复算从已有生成开始，不能重现优化器轨迹。 |
| D1–D5 人类参与 | 本轮没有人工标注、招募或人类实验。没有报酬、同意书、伦理批准或标注人员统计可报。预先准备的盲评包与模型判断不构成人工验证。 |
| E1 AI 协作 | Acknowledgments 声明 Codex 与生成模型的参与范围，包含设计、推导、代码、实验、检索、图和正文。稿件仍需署名作者独立核验。 |

## 筛查与有损编辑的核验

`python -m binding.asset_audit verify` 重新检查 700 个不重叠的合成人物标识、每个条件的实际提示及单词替换条件。直接提示只纳入 base 格式及相关变体，未包含所有系统提示。开发和测试原说法经等长、单词替换要求分别剩 46、162 组，唯一性与上下文要求进一步去掉 3、5 组。草稿被机器读者筛选的数据另有记录。

`python -m binding.warning_audit public` 对 25,172 份合成输入、1,920 份公开英文日记、400 份 B 与 240 份 NatRel 历史执行了本地词表计数。未命中电子邮件、链接、长电话号码、有限街道格式、带标签编号、粗话或伤害相关词项。此检查覆盖有限，对漏检、错误指代和间接泄露无保证。发布副本时仍需内容审查。

开发版受限原包 `ee6246deb233f2e9ee6bc89dbbf5cc3372f9a40cc34d2f3ec4f18206b4d1ecbd` 的 98,304 条初始调查回复有一条含地址样式的字串，由模型生成，无从确定是否与真实地址重合。同期 783,360 条评估及 1,277,952 条训练回复未触发这些模式。为便于复核保留不可变原包，不提供原包作为审稿副本。

执行 `python -m binding.replay_redact dev ee6246deb233f2e9ee6bc89dbbf5cc3372f9a40cc34d2f3ec4f18206b4d1ecbd` 对第一阶段的无效回复只替换该片段。`binding.task.evaluate` 所有字段逐项相同，训练奖均为零，结束状态和索引不变。只修改一个压缩调查文件、说明及哈希清单。含 174 个文件的副本 `1cc0807dccffd7072816c7bc247ac97760ebdf607c5eb7ac40404316ce466ea1` 通过隔离 CPU 重放，能识别被故意破坏的清单项。重新检查该副本未检出预设词项。目录为 `runs/bind27/replication/dev/` 下同摘要的子目录。测试版须按相同流程另查和重放，程序会拒绝未预期的其他命中。

## 第三方材料

- [survey2agent benchmark](https://github.com/TianchengY/multisource-membench) 的[数据](https://huggingface.co/datasets/ytc1997/multisource-membench)为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，代码为 Apache 2.0。解析日期特征，生成比较结果和独立模拟月份。
- Jeongho Yoon 与 Heuiseok Lim（2026）的 [CarryKV synthetic evaluation inputs](https://huggingface.co/datasets/yoonLM/CarryKV) 以 CC BY 4.0 提供原创合成部分。[数据条款](https://huggingface.co/datasets/yoonLM/CarryKV/blob/main/LICENSE.md) 排除了 NatRel 两个对话字段，预测和运行记录另无附加授权。仅作本地计算，不分发此类文本、预测或权重。研究中对选取的文本片段截断和重排。
- [Qwen3](https://huggingface.co/Qwen/Qwen3-8B)、[gpt-oss](https://huggingface.co/openai/gpt-oss-20b)、[Mistral](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506)、[OLMo 2](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct)、[Granite](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct) 的实际快照许可文件或卡片列出 Apache 2.0。未将模型权重打入复算包。

## 共享计算时段

2026-12-27 16:36 至 2026-12-28 15:06 UTC 的固定窗口覆盖四张 H100 80GB HBM3，每张 22.5 小时，合计 90 卡时。窗口覆盖两个研究的训练、开发、生成、复核、切换与空闲时段。两边报告指向同一窗口，总计只算一次。不能据此把某一张卡的整段使用量归给某项实验，也不能把一个窗口当作研究的全部成本。

每约 15 秒记录时间、卡号、占用显存、GPU 利用率和板卡功率。按[采样字段的含义](https://docs.nvidia.com/deploy/nvidia-smi/index.html)，GPU 利用率只对应设备报告的短采样期，不能推算实际 FLOP 比例。相邻采样点在窗口内按线性插值后的梯形积分，超过 30 秒的间隔留空。本窗口没有这样的间隔。合计 21,598 个样本，799 个样本的利用率为零。利用率的时间平均为 88.3%。板卡功率的积分约 46.71 kWh，不含 CPU、存储、冷却和其余基础设施。不得据此推算精确碳排放。

| 卡号 | 次数 | 零利用率样本 | 最高采样显存 MiB | 时间平均利用率 | 平均功率 W | 用电量 kWh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 5,399 | 227 | 79,933 | 90.85% | 513.41 | 11.552 |
| 5 | 5,399 | 196 | 80,091 | 91.51% | 528.11 | 11.882 |
| 6 | 5,400 | 201 | 72,193 | 82.49% | 489.79 | 11.020 |
| 7 | 5,400 | 175 | 71,391 | 88.35% | 544.69 | 12.255 |

本地工作目录 `joint-cost/2026-12-28T150600Z` 内两份数据均为独立只读副本。检测范围不涉及进程参数、账户、对话或模型内容。只跨项目物理复制以下三个文件。4 和 5 的原始采样来自 digital_doctor 的 `runs/rev27/telemetry.csv`，快照 SHA-256 为 `ac7d4468e704502206711fdb07fe71f2d44332597430a462c750f2081a5bde32`。6 和 7 来自 virtual_patient 的 `runs/bind27/telemetry.csv`，快照 SHA-256 为 `37e15eb2d8714f7de2d0f7bca9dbdf62a775425349135d9d29a3322f05193c21`。初始计量脚本由 digital_doctor 的 `revisit/window_cost.py`（`daa441ef87813e83720ed2a6b8d4beadf58b2e5476c2d1a61335fadf65519321`）物理复制至 virtual_patient 的 `binding/window_cost.py`，格式化后将最终独立副本复制回医生项目。两边使用的最终版本均为 `82224db6dee19e08fb5c721ae2a6e7b33d9cf53b35a85af96d3fbd2c4a1b9520`。每个项目只读取自己的副本，线性曲线、截断窗口、丢失间隔和时区测试通过，输出 `summary.json` 的 SHA-256 均为 `762ec08f46dab35bc80b1aa1c58f9e4b640e9ddb72944dfbd871a3066fa564ab`。

在各项目根目录，启用本地环境后以 `python -m binding.window_cost <本地快照目录> 2026-12-27T16:36:00Z 2026-12-28T15:06:00Z` 复核。
