"""External checks of inventory and grouping; measurement only.

The archive and target fields become visible here, after prediction.
"""

import gzip
import json
import re
from collections import Counter, defaultdict

import numpy as np

from . import relation_lookup as ll
from . import relation_store as rs
from . import retention as r
from . import retention_lock as lock
from .freeze import commit, hashof, load

LOOK = {
    "B": "309c996236b0270523466a0b46519a98c4f8ad4c4f490e9eed50edd63a88323e",
    "nat": "6143079d873ce110e192bb96459798debaab64c85745b7230fbf0fd35de906eb",
}


def symbolic(split):
    key = LOOK[split]
    rec = load(ll.ROOT / split / (key + ".json"))
    assert hashof(rec) == key and rec["split"] == split and rec["stamp"] == lock.check()
    return [rec["pairs"][str(j)] for j in range(r.COUNT[split])]


def official(b, split):
    branches = defaultdict(dict)
    for folder in ("controlled", "retention_controlled") if split == "B" else ("natrel", "retention"):
        with gzip.open(r.DATA / f"records/{folder}/qwen{b}.jsonl.gz", "rt") as f:
            for line in f:
                row = json.loads(line)
                if folder == "controlled":
                    name = row["pair_id"], row["history"], row["query_id"]
                    assert row["arm"] not in branches[name]
                    branches[name][row["arm"]] = (row["gold"], row["changed"], bool(row["correct"]))
                else:
                    for h in r.BRANCHES:
                        for q in row[h]:
                            name = row["id"], h, q["query_id"]
                            for method, record in q["arms"].items():
                                info = q["gold"], q["changed"] == "changed", bool(record["correct"])
                                assert branches[name].setdefault(method, info) == info
    n = len(branches)
    assert n == r.COUNT[split] * 8
    labels = set(next(iter(branches.values())))
    assert all(set(v) == labels for v in branches.values())
    return branches, sorted(labels)


def order(row):
    return ((row["intervention_target"] != "changed"), row["fact_id"])


def tensor(items, pairs, method):
    outcomes = []
    for entry, pair in zip(items, pairs, strict=True):
        assert entry["pair"] == hashof(pair)
        arr = []
        for h in r.BRANCHES:
            docs = {q["uid"]: q for q in entry["result"][h]["tests"]}
            vals = []
            for ref in sorted(pair[h]["questions"], key=order):
                val = docs[ref["id"]]
                assert (ref["fact_id"], ref["intervention_target"]) == (val["fact"], val["changed"])
                assert r.hashlib.sha256(ref["gold"].encode()).hexdigest() == val["gold"]
                vals.append(int(val["methods"][method]["correct"]))
            arr.append(vals)
        x = np.asarray(arr).prod(0)
        assert sum(x[:2]) == sum(entry["joint"][method]["changed"])
        assert sum(x[2:]) == sum(entry["joint"][method]["unchanged"])
        assert Counter(q["intervention_target"] for q in pair["H0"]["questions"]) == {"changed": 2, "unchanged": 2}
        outcomes.append(arr)
    t = np.asarray(outcomes, dtype=int)
    assert t.shape == (len(pairs), 2, 4)
    return t


def reference(b, split, pairs):
    bank, labels = official(b, split)
    ref = {}
    for k in labels:
        events = []
        for pair in pairs:
            rows = []
            for h in r.BRANCHES:
                vals = []
                for q in sorted(pair[h]["questions"], key=order):
                    gold, changed, hit = bank[(pair["id"], h, q["id"])][k]
                    assert changed == (q["intervention_target"] == "changed") and gold == q["gold"]
                    vals.append(int(hit))
                rows.append(vals)
            events.append(rows)
        ref[k] = np.array(events, dtype=int)
    return ref


def measures(t):
    return dict(
        changed=t[:, :, :2].prod(1).mean(1),
        same=t[:, :, 2:].prod(1).mean(1),
        accuracy=t[:, :, :2].mean((1, 2)),
        retained=t[:, :, 2:].mean((1, 2)),
        complete=t.prod((1, 2)),
    )


def summarize(t):
    return {k: float(v.mean()) for k, v in measures(t).items()}


def independent(pairs, items, tok):
    stats = Counter()
    lengths = []
    for pair, entry in zip(pairs, items, strict=True):
        memory = r.inventory(pair, r.native().rb)
        groups = rs.inventory_groups(memory)
        for h in r.BRANCHES:
            doc = pair[h]
            src = doc["history_text"]
            trace = entry["result"][h]["trace"]
            ids, serialized = ll.write(src, memory, tok)
            assert trace == serialized
            states = ll.decode(tok.decode(ids["match"], clean_up_tokenization_spaces=False))
            by_field = Counter((x, y) for x, title, y in states)
            assert len(ids["match"]) <= len(tok.encode(memory, add_special_tokens=False))
            lengths.append((len(ids["match"]), trace["budget"]))
            stats["exact_tables"] += by_field == Counter((t["entity"], t["value"]) for t in doc["facts"])
            stats["histories"] += 1
            stats["same_as_nearest"] += ids["match"] == ids["nearest"]
            stats["stored_facts"] += len(states)
            stats["gold_facts"] += len(doc["facts"])
            for q in doc["questions"]:
                found = next(c for c in entry["result"][h]["tests"] if c["uid"] == q["id"])
                val = tok.decode(found["methods"]["match"]["tokens"], clean_up_tokenization_spaces=False)
                stats["query"] += 1
                stats["exact"] += val == q["gold"]
            # A separate co-occurrence audit. The evaluation mask does
            # not take part in matching, tie breaking or reconstruction.
            lines = [set(re.findall(r"\w+", s.casefold())) for s in re.split(r"[!?;\n.]+", src)]
            for group in groups:
                stats["roles"] += 1
                for subject in group.subjects:
                    stats["subjects"] += 1
                    values = {
                        v for line in lines if subject.casefold() in line for v in group.choices if v.casefold() in line
                    }
                    stats[f"cardinality-{len(values)}"] += 1
                    if len(values) == 1:
                        stats["unique_valid"] += by_field[subject, next(iter(values))] > 0
    return dict(counts=dict(stats), lengths=lengths)


def audit(split, tok):
    pairs = r.rows(split)
    rec = symbolic(split)
    check = independent(pairs, rec, tok)
    print(split, check["counts"], np.mean(check["lengths"], axis=0), flush=True)
    arms = {"lookup/" + m: tensor(rec, pairs, m) for m in ll.METHODS}
    for b in lock.SIZES:
        for key, t in reference(b, split, pairs).items():
            arms[f"{b}/{key}"] = t
    for key, t in arms.items():
        print(key, " ".join(f"{v * 100:.2f}" for v in summarize(t).values()), flush=True)
    value = dict(
        split=split,
        stamp=lock.check(),
        code=r.identity(__file__),
        audit=check,
        stats={k: summarize(t) for k, t in arms.items()},
    )
    commit(r.HERE / "reference" / (hashof(value) + ".json"), value)
    print(hashof(value), flush=True)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(r.model(4), local_files_only=True)
    for part in lock.SPLITS:
        audit(part, tok)
