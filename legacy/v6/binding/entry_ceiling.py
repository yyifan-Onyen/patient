"""Where could a correction that preserves supported strings possibly help?

The numerator is a count of original successes plus pairs still compatible
with an oracle repair of all unsupported replies. Learning a repair or
recovering the actual association from an unpaired list is a separate task.
"""

import argparse
from collections import Counter

import numpy as np

from . import entry_domain as v
from . import relation_scores as parent
from . import relation_verify as grade
from . import retention as r
from . import retention_lock as plan
from .freeze import commit, hashof


def outcomes(tokenizer, rows, pairs, m):
    facts = []
    matrix = []
    types = Counter()
    branches = Counter()
    for pair, row in zip(pairs, rows, strict=True):
        memory = r.inventory(pair, r.native().rb)
        cells = []
        for arm in r.BRANCHES:
            cols = {q["uid"]: q["methods"][m] for q in row["result"][arm]["tests"]}
            values = []
            for q in sorted(pair[arm]["questions"], key=grade.order):
                prompt = v.render(pair, q)
                large, small = v.domain(memory, prompt)
                assert v.normalize(q["gold"]) in {v.normalize(x) for x in small}
                item = cols[q["id"]]
                z = v.decode(tokenizer, item["tokens"])
                correct = item["correct"]
                wide = v.mentions(z, large)
                narrow = v.mentions(z, small)
                assert int(correct) <= int(narrow) <= int(wide)
                counterpart = item["canonical"]
                typ = q["relation"]
                types[typ + " n"] += 1
                types[typ + " correct"] += int(correct)
                if not correct:
                    if counterpart and counterpart.isdecimal():
                        types[typ + " numeric"] += 1
                        types[typ + " inventory numeric"] += int(counterpart in large)
                    if wide and not narrow:
                        types[typ + " other role"] += 1
                    if not wide:
                        types[typ + " no value"] += 1
                values.append([int(correct), int(correct or not wide), int(correct or not narrow)])
                branches.update(all=1, supported=int(narrow), invalid=int(not wide), other=int(wide and not narrow))
                facts.append((z, narrow, wide, correct))
            cells.append(values)
        matrix.append(cells)
    data = np.array(matrix)
    assert data.shape == (len(pairs), 2, 4, 3)
    assert np.all(data[..., 0] <= data[..., 1]) and np.all(data[..., 1] <= data[..., 2])
    assert np.array_equal(data[..., 0], grade.tensor(rows, pairs, m))
    scores = {label: grade.summarize(data[..., j]) for j, label in enumerate(("original", "all", "field"))}
    return dict(status=hashof(facts), types=dict(types), branches=dict(branches), scores=scores)


def audit(part, group):
    from transformers import AutoTokenizer

    stamp = plan.check()
    pairs = r.rows(part)
    outputs = {}
    assets = {}
    for b in plan.SIZES:
        tokenizer = AutoTokenizer.from_pretrained(r.model(b), local_files_only=True)
        for names in plan.NETWORKS[: 1 if group == "first" else 2]:
            rows, label = parent.records(b, part, names, pairs)
            assets[label] = hashof(rows)
            for m in names:
                rec = outcomes(tokenizer, rows, pairs, m)
                outputs[str(b) + "/" + m] = rec
                print(
                    part,
                    b,
                    m,
                    *(round(100 * rec["scores"][s]["changed"], 2) for s in ("original", "all", "field")),
                    rec["branches"]["other"],
                    rec["branches"]["invalid"],
                    flush=True,
                )
                if m == "bridge" and part == "B":
                    print({k: z for k, z in rec["types"].items() if k.startswith("project")}, flush=True)
    record = dict(
        study="post hoc",
        code=r.identity(__file__),
        parent=stamp,
        part=part,
        parser=r.identity(v.__file__),
        cohort=group,
        inputs=assets,
        estimates=outputs,
    )
    path = r.HERE / "entry-context" / "repair-limit" / part / hashof(record)
    commit(path / "report.json", record)
    print(part, hashof(record))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("part", choices=("B", "nat"))
    arg.add_argument("group", choices=("first", "both"))
    a = arg.parse_args()
    audit(a.part, a.group)
