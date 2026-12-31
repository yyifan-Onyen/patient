# ACL oral 论文怎么写、怎么画

2026-12-31 整理，只学做法，不用别人的图和句子。

**怎么核实是 oral。** 只收会议官方程序里标为 oral 的论文：2023 年看[线上会场的场次页](https://virtual2023.aclweb.org/sessions.html)（场次名带 “(Oral)”），2025 年看[程序页](https://2025.aclweb.org/program/)链接的官方表格（`IP-Oral`），2026 年看[程序页](https://2026.aclweb.org/program/)链接的官方表格（场次名为 “Oral Session …”）。2024 年没有找到公开的 oral 名单，所以没有收。

**读了多少。** 11 篇都读了引言，看了前几页的图。带 * 的 8 篇还读了实验设置和主结果。附录没有读。

## 逐篇记录

| 论文 | 场次 | 第一张图 | 方法图 | 图注词数（第一张 / 方法图） |
|---|---|---|---|---|
| [PUPPET](https://aclanthology.org/2026.acl-long.121/)*，标准化病人 | 2026，NLP Applications 1 | 图 1 是真实数据的分布，四种方法和真值并排。图 2 是一段有错误的咨询对话，四种回复一行一个，关键词上色，右侧打勾打叉 | 一段对话走完全程，箭头编号 1–6，规则和真值都画成实物 | 10 / 84 |
| [Codified Decision Trees](https://aclanthology.org/2026.acl-long.568/)*，角色扮演 | 2026，Dialogue and Interactive Systems | 左边一个场景，右边一棵树，走过的节点打勾，最后是角色说的话 | 同一个角色，聚类、提假设、验证三步，四种情形各一格 | 6 / 7 |
| [MeepleLM](https://aclanthology.org/2026.acl-long.850/)*，模拟玩家 | 2026，Human-AI Interaction | 上排是真人流程，下排是模型流程，不同玩家说不同的短句，两个难点直接标在图上 | 数据流水线，每步写真实数量 | 40 / 25 |
| [DPWriter](https://aclanthology.org/2026.acl-long.647/)*，强化学习与多样性 | 2026，Natural Language Generation 1 | 三种做法三行，只差一个色块，右侧两个词写结论 | 一条真实指令走到两个成品，没选中的分支变淡 | 21 / 46 |
| [Human-Like Editing](https://aclanthology.org/2026.acl-long.1789/)*，奖励设计 | 2026，Sentiment Analysis … | 两个真实句子的修改过程，三条标准标在对应位置 | 策略、三个打分器、总奖励连成回路，框上直接写正文里的符号 | 59 / 36 |
| [G²RPO-A](https://aclanthology.org/2026.acl-long.206/)，GRPO | 2026，Question Answering 1 | 一条真实训练曲线，图注第一句就是结论 “Naive guidance does not help” | 一组回复画成格子，标出哪些受引导 | 56 / 37 |
| [UserMirrorer](https://aclanthology.org/2026.acl-long.273/)*，用户模拟 | 2026，Computational Social Science … | 一个具体的用户场景 | 四个分区从左到右，框里写概率符号 | 6 / 9 |
| [Embracing Imperfection](https://aclanthology.org/2025.acl-long.488/)*，模拟学生 | 2025，Computational Social Science … | 同一个问题，普通做法答得太好，新方法答 “I don't know”，差别处变红。图 2 用柱图证明问题普遍存在 | 三个阶段三种底色，用同一个学生的真实记录 | 24 / 114 |
| [Persona Dynamics](https://aclanthology.org/2025.acl-long.1515/)，性格与行动 | 2025，Human-centered NLP | 一段游戏记录，被选中的动作上色，得分直接标出 | 公式就写在图中间的框里 | 29 / 28 |
| [Client Reactions](https://aclanthology.org/2023.acl-long.577/)*，咨询对话 | 2023，Computational Social Science … | 同一句咨询师的话，两种来访者反应，再分出两种下一步 | 两张分类表，用箭头表示谁影响谁 | 12 / 58 |
| [Reward Gaming](https://aclanthology.org/2023.acl-long.262/)，奖励被钻空子 | 2023，Generation | 两条真实曲线并排：奖励在涨，坏现象也在涨 | 无 | 71 / — |

## 可以直接用的做法

1. **第一张图只讲一件事：同样的输入，两种结果。** 输入画一次，旧做法和新方法上下或左右对照，不同的地方上色，旁边一个勾或叉。
2. **用一个真实例子走完整张方法图。** 对话、判断、分数、公式都落在这个例子上，读者不用自己代入。
3. **公式放在它起作用的那一格，符号与正文一致。** 一格一个公式，不在图里解释。
4. **第一张图旁边放一小块真实数据。** 一条曲线或几个点就够，用来说明问题不是个例。
5. **图里只写短词，长话交给图注。** 第一张图的图注在 6 到 71 词之间，方法图在 7 到 114 词之间。写得好的第一句就是结论（G²RPO-A）。
6. **引言按四步走：为什么需要、现在差在哪、一个核心想法、怎么验证。** 讲“差在哪”时直接指着图里的例子说（PUPPET、Embracing Imperfection、Human-Like Editing），或者指着一条失败的曲线说（G²RPO-A）。11 篇里有 4 篇确认用三条左右的列表写贡献。
7. **实验先说要回答哪几个问题，再给主表**（MeepleLM、UserMirrorer）。小标题直接写结论（PUPPET、Embracing Imperfection）。消融每次只去掉一个部件，并说明哪一项变差。
8. **有代价就写出来。** Human-Like Editing 写明多轮修改后流畅度和与原文的相似度都会下降。

## 我们用在哪里

| 做法 | 图和正文 |
|---|---|
| 1 | teaser (a)：同一句 “No, it is three times.”，两种医生话轮，一对一错 |
| 1、4 | teaser (b) 引用已存的回复，大家都说的词是灰色，只有自己说的词上色。(c) 是主表里的五个点 |
| 2、3 | 方法图用训练集里的一组真实对话，三个分区各放一个公式 |
| 5 | 图里的句子改成图标和短词。两条图注约 105 和 150 词，仍比多数论文长，因为要交代哪些是构造的、哪些是真实数据 |
| 6 | 引言讲第二个问题时指向图 1(b)，并给出 4B 的实测数字 |
| 7 | 主结果的小标题改为结论句。两组消融各回答一个问题，这一点原来就是这样 |
| 8 | 正文写明 Case 下降，也写明合并比只用身份奖励损失了多少 Manner |
