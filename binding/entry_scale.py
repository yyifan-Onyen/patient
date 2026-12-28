"""A fixed, separate 14B replication and two order controls.

The histories are public and have been used for 4B and 8B. This is
transfer across model size, conditional on this history distribution.
Prediction has no access to the scoring functions. The bank of 14B
predictions is committed before any aggregate on these outputs.
"""

import argparse
import gzip
import json
from functools import lru_cache
from pathlib import Path
from time import monotonic

import numpy as np

from . import entry_domain as domain
from . import entry_spacing as spacing
from . import entry_state as original
from . import relation_scores as stat
from . import relation_verify as grade
from . import retention as source
from .freeze import attest, commit, hashof, load

ROOT = source.HERE / "spacing14"
PLAN = ROOT / "plan.json"
CLOSED = ROOT / "predictions.json"
GROUPS = ("B", "nat")
FOLDERS = {"B": ("retention_controlled",), "nat": ("natrel", "retention")}
BASE = ("carry", "snapkv_head", "snapkv_head_noS", "snapkv_head_fullS")
RELEASE = {"B": BASE, "nat": (*BASE, "global_attn", "sink_recent", "full", "text")}
SEEDS = {"B": 1420291, "nat": 1420292}
FILES = (
    "entry_scale",
    "entry_spacing",
    "entry_order",
    "entry_domain",
    "entry_state",
    "relation_store",
    "relation_scores",
    "relation_verify",
    "retention",
    "freeze",
    "sample",
    "assessment",
)
BACKEND = "cpu"
THREADS = 20
NREP = 30000
SIZE = 14
METHODS = spacing.STYLES
PREVIOUS = {
    "B": "78d9aa229899aa0e60e15b62a712a566f28bd82bb3dce1147b281f2eee4fb5a4",
    "nat": "59502ef367e366f6237baa48949b3b8fd21647f132267c8adb488a0ece68d9eb",
}


def cols(key):
    return (*METHODS, *("published/" + v for v in RELEASE[key]))


def jobs(key):
    return [(spacing.MOVE, n) for n in cols(key) if n != spacing.MOVE]


def compressed(key):
    return ["published/" + n for n in RELEASE[key] if n not in ("full", "text")]


def spec():
    import torch
    import transformers

    return dict(
        note="Exploratory transfer to one further size, original histories already studied",
        backend=BACKEND,
        size=SIZE,
        threads=THREADS,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        assets=source.verify(),
        revision=source.REV,
        native=source.REPO,
        model=source.identity(attest("q14")),
        styles=METHODS,
        source={n: source.identity(Path(__file__).with_name(n + ".py")) for n in FILES},
        set={
            k: dict(
                n=source.COUNT[k],
                rows=hashof(source.rows(k)),
                orders=PREVIOUS[k],
                seed=SEEDS[k],
                jobs=jobs(k),
                baseline=compressed(k),
            )
            for k in GROUPS
        },
        inference=dict(
            queries="dual success on changed questions, history pairs resampled together",
            family="one per dataset, maximum centered studentized and separate bound for constants",
            draws=NREP,
            account="equal weight per pair, average the two changed questions",
            contrast="weave vs plain, rotate, precede, align, and published records",
            best="minimum difference from compressed archived scores, simultaneous projections",
        ),
    )


def verify():
    current = hashof(spec())
    assert hashof(load(PLAN)) == current
    return current


def register():
    assert not PLAN.exists() and not CLOSED.exists() and not (ROOT / "records").exists()
    commit(PLAN, spec())
    print("Registered", verify(), flush=True)


@lru_cache(maxsize=1)
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(source.model(SIZE), local_files_only=True)


def prep():
    import torch

    assert torch.get_num_threads() == THREADS
    be, software, context = source.prepare(SIZE, BACKEND)
    assert context == dict(threads=THREADS) and software["weights"] == source.identity(attest("q14"))
    return be, software


def visible(pair, branch):
    row = pair[branch]
    return dict(
        src=row["history_text"],
        memory=source.inventory(pair, source.native().rb),
        prompts=[domain.render(pair, q) for q in row["questions"]],
    )


def generate(be, src, memory, prompts):
    import torch

    with torch.inference_mode():
        start = monotonic()
        states, bill = spacing.build(be, src, memory)
        assert len(states) == len(METHODS) and len(prompts) == 4
        output = []
        for q in prompts:
            ids = be.query_ids(q)
            local = {}
            for k in METHODS:
                state = states[k]
                assert state.get_seq_length() == bill["prefix"] + bill["length"]
                sample = be.generate(ids, state)
                answer = sample["answer_token_ids"]
                assert domain.decode(be.tokenizer, answer) == sample["answer"]
                assert state.get_seq_length() == bill["prefix"] + bill["length"]
                local[k] = answer
            output.append(dict(query=hashof(q), ids=local))
        return dict(trace=bill, tests=output, elapsed=monotonic() - start)


def path(part, i):
    return ROOT / "records" / part / f"{i:04d}.json"


def validate(trace, inputs):
    assert len(trace["tests"]) == len(inputs["prompts"])
    for row, q in zip(trace["tests"], inputs["prompts"], strict=True):
        assert set(row["ids"]) == set(METHODS) and row["query"] == hashof(q)
        for v in row["ids"].values():
            assert len(v) <= source.native().rb.ANSWER_CAP and all(type(i) is int and i >= 0 for i in v)
    meta = trace["trace"]
    orders = spacing.options(inputs["src"], inputs["memory"], tok())
    assert len({k["bytes"] for k in meta["writer"].values()}) == 1
    for name, seq in orders.items():
        detail = meta["writer"][name]
        assert spacing.writer.plain_trace(seq) == {k: v for k, v in detail.items() if k not in ("bytes", "seconds")}
    return {k: hashof(orders[k].slots) for k in METHODS}


def run():
    key = verify()
    be, metadata = prep()
    commit(ROOT / "environment.json", metadata)
    begin = monotonic()
    for s in GROUPS:
        for i, pair in enumerate(source.rows(s)):
            target = path(s, i)
            req = {h: visible(pair, h) for h in source.BRANCHES}
            if not target.exists():
                assert not CLOSED.exists()
                ans = {h: generate(be, **req[h]) for h in source.BRANCHES}
                commit(target, dict(plan=key, part=s, idx=i, views=hashof(req), outputs=ans))
            doc = load(target)
            assert doc["plan"] == key and doc["views"] == hashof(req)
            for h in source.BRANCHES:
                validate(doc["outputs"][h], req[h])
            print(s, i, round(monotonic() - begin, 2), hashof(doc)[:20], flush=True)
    print("Fixed", seal(), flush=True)


def seal():
    key = verify()
    files = {}
    for s in GROUPS:
        clauses = []
        for i, pair in enumerate(source.rows(s)):
            item = load(path(s, i))
            req = {h: visible(pair, h) for h in source.BRANCHES}
            assert (item["plan"], item["part"], item["idx"], item["views"]) == (key, s, i, hashof(req))
            for h in source.BRANCHES:
                clauses.append(validate(item["outputs"][h], req[h]))
            files[f"{s}/{i}"] = hashof(item)
        assert hashof(clauses) == PREVIOUS[s]
        assert len(list(path(s, 0).parent.glob("*.json"))) == source.COUNT[s]
    stamp = dict(plan=key, environment=source.identity(ROOT / "environment.json"), files=files)
    commit(CLOSED, stamp)
    return hashof(stamp)


def archive(part):
    lookup = {}
    for folder in FOLDERS[part]:
        with gzip.open(source.DATA / f"records/{folder}/qwen14.jsonl.gz", "rt") as stream:
            for record in map(json.loads, stream):
                for h in source.BRANCHES:
                    for q in record[h]:
                        for name, arm in q["arms"].items():
                            key = (record["id"], h, q["query_id"], name)
                            assert key not in lookup
                            lookup[key] = (q["gold"], q["changed"], int(arm["correct"]))
    arrays = {name: [] for name in RELEASE[part]}
    for item in source.rows(part):
        for name in RELEASE[part]:
            sample = []
            for h in source.BRANCHES:
                block = []
                for q in sorted(item[h]["questions"], key=grade.order):
                    answer, changed, ok = lookup.pop((item["id"], h, q["id"], name))
                    assert (answer, changed) == (q["gold"], q["intervention_target"])
                    block.append(ok)
                sample.append(block)
            arrays[name].append(sample)
    assert not lookup
    return {"published/" + k: np.asarray(v, dtype=int) for k, v in arrays.items()}


def predictions(part, stamp):
    assert hashof(load(CLOSED)) == stamp
    native = source.native()
    metadata = load(CLOSED)["files"]
    records = []
    for i, item in enumerate(source.rows(part)):
        doc = load(path(part, i))
        assert metadata[f"{part}/{i}"] == hashof(doc)
        result = {}
        for h in source.BRANCHES:
            tests = []
            for q, obs in zip(item[h]["questions"], doc["outputs"][h]["tests"], strict=True):
                assert obs["query"] == hashof(domain.render(item, q))
                vals = {}
                for key, ids in obs["ids"].items():
                    text = domain.decode(tok(), ids)
                    if part == "nat":
                        score = native.nr.score(text, q)
                    else:
                        score = native.rb.scored(dict(answer=text, answer_token_ids=ids), q, native.rb.base_config())
                    vals[key] = dict(correct=bool(score["correct"]))
                tests.append(
                    dict(
                        uid=q["id"],
                        fact=q["fact_id"],
                        changed=q["intervention_target"],
                        gold=source.hashlib.sha256(q["gold"].encode()).hexdigest(),
                        methods=vals,
                    )
                )
            result[h] = dict(tests=tests)
        records.append(dict(pair=hashof(item), result=result, joint=source.joint(result, METHODS)))
    return {name: grade.tensor(records, source.rows(part), name) for name in METHODS}


def quantify(part, bank):
    assertions = {}
    measures = {}
    assert set(bank) == set(cols(part))
    for name, arr in bank.items():
        assert arr.shape == (source.COUNT[part], 2, 4) and np.isin(arr, [0, 1]).all()
        paired = arr.prod(1)
        measures[name] = paired[:, :2].mean(1)
        assertions[name] = dict(
            changed=int(paired[:, :2].sum()),
            stable=int(paired[:, 2:].sum()),
            solo=int(arr.sum()),
            complete=int(paired.prod(1).sum()),
            proof=hashof(arr.tolist()),
        )
    info = stat.bootstrap(measures, SEEDS[part], NREP, jobs(part))
    refs = compressed(part)
    select = [
        [d["mean"], *q]
        for d, q in zip(info["differences"], info["coverage"]["0.975"]["limits"], strict=True)
        if d["b"] in refs
    ]
    assert len(select) == len(refs)
    gap = np.min(select, axis=0)
    best = max(assertions[k]["changed"] for k in refs)
    expected = (assertions[spacing.MOVE]["changed"] - best) / (2 * source.COUNT[part])
    assert abs(gap[0] - expected) < 1e-12
    return dict(
        metrics=assertions,
        inference=info,
        leaders=[k for k in refs if assertions[k]["changed"] == best],
        gap=gap.tolist(),
    )


def score():
    assert CLOSED.exists()
    stamp = seal()
    report = {}
    for part in GROUPS:
        report[part] = z = quantify(part, predictions(part, stamp) | archive(part))
        print(part, z["leaders"], z["gap"], flush=True)
        for key, t in z["metrics"].items():
            print(key, t["changed"], t["stable"], t["complete"])
    s = dict(plan=verify(), observed=stamp, results=report)
    commit(ROOT / "results.json", s)
    print("Completed", hashof(s), flush=True)


def test():
    spacing.tests()
    spec()
    for part in GROUPS:
        check = archive(part)
        assert len(check) == len(RELEASE[part])
        gen = np.random.default_rng(SEEDS[part])
        bank = {k: gen.integers(2, size=(source.COUNT[part], 2, 4)) for k in cols(part)}
        bank["plain"] = bank[spacing.MOVE]
        z = quantify(part, bank)
        assert z["inference"]["differences"][0]["mean"] == 0
        assert len(z["inference"]["differences"]) == len(bank) - 1
        print(part, "checked", len(bank), len(check), flush=True)


def pilot():
    """Dev-only test that archived and new execution agree on shared arms."""
    import torch

    be, _ = prep()
    pair = source.rows("dev")[0]
    h = source.BRANCHES[0]
    req = visible(pair, h)
    first = METHODS[:3]
    with torch.inference_mode():
        a, b = original.build(be, req["src"], req["memory"], first)
        c, d = spacing.build(be, req["src"], req["memory"])
        assert all(source.native().rb.equal(a[k], c[k]) for k in first)
        assert all(b["writer"][k]["bytes"] == d["writer"][k]["bytes"] for k in first)
    doc = generate(be, **req)
    validate(doc, req)
    print("3 pairs of cache states equal, 5 writers and 20 output sequences validated", flush=True)


if __name__ == "__main__":
    commands = dict(test=test, pilot=pilot, register=register, verify=lambda: print(verify()), run=run, score=score)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=commands)
    commands[parser.parse_args().mode]()
