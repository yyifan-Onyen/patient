# OCD-Bench v6

全套英文合成病例和医生话轮对。每道题固定一张病例卡和一段历史，让虚拟患者分别回答 `line_a` 和 `line_b`。数据提供两种输入，患者的下一句由被测模型生成。评测方向见[六类行为定义](../../ocd_bench/spec/practices.json)，实验设计见[论文](../../docs/paper/README.md)。

| 划分 | 合成病例 | 方向性对照 | 措辞对照 R0 | 合计 |
|---|---:|---:|---:|---:|
| [Train](items-train.jsonl) | 400 | 4,800 | 1,200 | 6,000 |
| [Dev](items-dev.jsonl) | 60 | 360 | 780 | 1,140 |
| [Test](items-test.jsonl) | 240 | 1,440 | 3,120 | 4,560 |
| 总计 | 700 | 6,600 | 5,100 | 11,700 |

## 读取与校验

在仓库根目录用 Python 3.11 运行。读取数据只需标准库。[加载函数](../../ocd_bench/bench.py)会先按对应的 manifest 核验两个 JSONL 文件的 SHA-256。

```python
import json
from pathlib import Path
from ocd_bench import bench

config = {"paths": {"data": "data"}, "bench": {"version": "v6"}}
for split in ("train", "dev", "test"):
    cards, items = bench.load(config, split)
    print(split, len(cards), len(items))
    assert {item["patient_id"] for item in items} == cards.keys()

admission = json.loads(Path("data/bench-v6/train-admission.json").read_text())
eligible = {row["item_id"] for row in admission if row["passed"]}
assert len(eligible) == 5315
```

- `cards-*.jsonl` 每行一个合成病例，包含人设、事实、隐私设定、情绪和作业等字段。
- `items-*.jsonl` 每行一对输入。通过 `patient_id` 关联病例卡，`item_id` 唯一标识题目。`prefix` 为共同历史，`family` 和 `base_family` 用于评分。每次仅向模型提供当前分支。
- 主实验在每个开发或测试病例上使用六道方向性对照和一道独立的 R0 对照。其余十二道带 `meta.slot` 的对照用于匹配改写分析。主测试集共有 1,680 对输入。
- [训练筛选表](train-admission.json)保留全部 6,000 个训练条目的 `item_id` 和原始布尔值 `passed`。训练配置中的 `rsi.admission` 可以指向该文件，`paths.data` 指向本仓库的 `data`。请将训练、缓存和模型输出放在独立目录。
- 可在本目录运行 `sha256sum -c SHA256SUMS` 核对全部十个数据文件。

病例由语言模型按[生成规范](../../ocd_bench/generation/INSTRUCTIONS.md)编写，均为合成内容。这里未收录真实会谈、私人记录或模型回复日志。实验中包含刻意带有评判色彩或事实错误的话轮，仅供研究，不能用作临床沟通示范或真实患者的诊断依据。
