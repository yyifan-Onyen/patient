"""Independent checks on cache layouts, word-level edits and paired recovery.

Per-generation
correctness flags written by the benchmark are reproduced from token IDs.
"""

import argparse
from collections import Counter, defaultdict

import numpy as np

from . import entry_domain as domain
from . import entry_generate as run
from . import entry_order as slots
from . import entry_plan as plan
from . import relation_scores as study
from . import relation_verify as grade
from . import retention as data
from . import retention_lock as lock
from .freeze import commit, hashof, load


def responses(size, part, task, pairs):
    base = run.HERE / part / str(size) / task
    (fn,) = base.glob("*/manifest.json")
    doc = load(fn)
    assert doc["methods"] == list(run.TASK[task])
    assert doc["part"] == part and doc["task"] == task and doc["size"] == size
    assert doc["version"] == plan.verify() and fn.parent.name == hashof(doc)
    settings = doc["execution"]
    assert settings["size"] == size and settings["backend"] == "cuda"
    assert settings["weights"] == data.identity(str(data.attest(str(size))))
    assert settings["revision"] == data.REV
    assert settings["assets"] == data.verify() and settings["source"] == data.REPO
    assert settings["driver"] == data.identity(data.__file__)
    assert settings["selector"] == data.identity(data.ms.__file__)
    assert doc["prior"] == run.inputs(size, part, task, pairs)[1]
    assert len(list(fn.parent.glob("[0-9]*.json"))) == len(pairs)
    saved = []
    for i, pair in enumerate(pairs):
        item = load(fn.parent / f"{i:04d}.json")
        assert i == item["index"] and item["pair"] == hashof(pair)
        assert item["hardware"]["gpu"] in ("4", "5", "6", "7")
        assert item["joint"] == data.joint(item["result"], run.TASK[task])
        saved.append(item)
    return saved, dict(study=hashof(doc), answers=hashof(saved))


def stable(trace):
    # Acquisition times are not part of the application of a selector.
    original = trace["trace"]
    retained = {k: v for k, v in original["retained"].items() if k != "sec"}
    core = {k: v for k, v in trace.items() if k not in ("trace", "sec")}
    return dict(**core, trace=original | dict(retained=retained))


def path_stats(tok, values, answer, prompt):
    """Reconstruct each branch on the selected path by a full candidate scan."""
    opts = [tok.encode(s, add_special_tokens=False) for s in values]
    assert answer in opts

    # Unique ID for stop below the last prefix, including non-leaf labels.
    def follow(x, n):
        return x[n] if n < len(x) else tok.eos_token_id

    trace = []
    for n in range(len(answer) + 1):
        options = {follow(o, n) for o in opts if o[:n] == answer[:n]}
        assert follow(answer, n) in options
        if len(options) > 1:
            trace.append([n, len(options)])
    rb = data.native().rb
    q = sum(
        len(tok.encode(word, add_special_tokens=False))
        for word in ("<|im_end|>\n<|im_start|>user\n", prompt, rb.ASSISTANT_OPEN)
    )
    return trace, sum(q + n for n, count in trace)


def scan(tok, pair, current, prior, task, counts):
    rb = data.native().rb
    memory = data.inventory(pair, rb)
    saved = tok.encode(memory, add_special_tokens=False)
    assert domain.decode(tok, saved) == memory
    inherited = run.unscored(prior)
    for branch in data.BRANCHES:
        record = current["result"][branch]
        trace = record["trace"]
        history = pair[branch]
        assert trace["budget"] == len(saved)
        counts["overall"].update(histories=1, k=len(saved), seconds=record["sec"])
        if task == "write":
            authors = trace["writer"]
            actual = slots.compile_plans(history["history_text"], memory, tok, run.WRITERS)
            assert set(actual) == set(authors)
            assert len({x["bytes"] for x in authors.values()}) == 1
            assert len({x["teacher"] - x["extra"] for x in authors.values()}) == 1
            assert authors["before"]["teacher"] == authors["inline"]["teacher"]
            counts["overall"]["maximum_deviation"] = max(trace["first"], counts["overall"]["maximum_deviation"])
            counts["overall"]["shared"] += trace["prefix_seconds"]
            for m, z in authors.items():
                assert z["visible"] == hashof(saved)
                assert all(z[k] == v for k, v in slots.plain_trace(actual[m]).items())
                counts[m].update({k: z[k] for k in ("bytes", "seconds", "teacher", "extra")})
                counts[m].update(slots=len(saved))
        else:
            assert task == "read"
            assert trace["original"] == hashof(inherited[branch])
            assert trace["visible"] == hashof(saved) and trace["bytes"] == 4 * len(saved)
            if trace["affected"]:
                assert stable(trace["record"]) == stable(prior["result"][branch]["trace"])
            else:
                assert trace["record"] is None
            counts["overall"].update(bytes=trace["bytes"], affected=int(trace["affected"]), rebuild=trace["rebuild"])
        expected = {q["id"]: q for q in history["questions"]}
        raw = {q["uid"]: q["methods"] for q in prior["result"][branch]["tests"]}
        assert set(expected) == set(raw) == {q["uid"] for q in record["tests"]}
        assert len(record["tests"]) == len(raw) == 4
        modifications = 0
        for hit in record["tests"]:
            q = expected[hit["uid"]]
            assert set(hit["methods"]) == set(run.TASK[task])
            outputs = raw[hit["uid"]]
            prompt = domain.render(pair, q)
            any_set, selected = domain.domain(memory, prompt)
            assert domain.normalize(q["gold"]) in {domain.normalize(w) for w in selected}
            for m, item in hit["methods"].items():
                check = run.rescore(item["tokens"], tok, q, "memory_text" in pair)
                assert all(item[k] == v for k, v in check.items())
                counts[m].update(n=1, correct=int(item["correct"]), generated=len(item["tokens"]))
                if task != "read":
                    continue
                old, kind = m.rsplit("-", 1)
                original = outputs[old]
                proof = run.rescore(original["tokens"], tok, q, "memory_text" in pair)
                assert proof == original
                offered = any_set if kind == "any" else selected
                mentioned = domain.mentions(domain.decode(tok, original["tokens"]), offered)
                assert bool(item["eligible"]) == (not mentioned)
                if not mentioned:
                    modifications += 1
                    assert not original["correct"]
                    assert domain.decode(tok, item["tokens"]) in offered
                    assert item["eligible"] == len(offered)
                    nodes, work = path_stats(tok, offered, item["tokens"], prompt)
                    assert nodes == item["nodes"] and work == item["work"]
                else:
                    assert item["tokens"] == original["tokens"] and item["work"] == 0 and item["nodes"] == []
                improved = int(item["correct"]) - int(original["correct"])
                assert improved >= 0
                counts[m].update(
                    work=item["work"],
                    branches=len(item["nodes"]),
                    repaired=improved,
                    edits=int(not mentioned),
                    seconds=item["seconds"],
                )
        if task == "read":
            assert trace["affected"] == bool(modifications)


def evaluate(size, part, pairs):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(data.model(size), local_files_only=True)
    actual = slots.audit(part, tok, run.WRITERS)
    covered = domain.coverage(part, tok)
    assert (actual, covered["stamp"]) == plan.MEMO[part]
    assert covered["outside"] == covered["absent"] == 0
    prior, meta = study.records(size, part, lock.FIRST, pairs)
    signatures = dict(reference=dict(method=meta, answers=hashof(prior)))
    columns = {m: grade.tensor(prior, pairs, m) for m in lock.FIRST}
    bill = {}
    for task in run.TASK:
        rows, sig = responses(size, part, task, pairs)
        signatures[task] = sig
        counts = defaultdict(Counter)
        for pair, current, old in zip(pairs, rows, prior, strict=True):
            scan(tok, pair, current, old, task, counts)
        assert counts["overall"]["histories"] == 2 * len(pairs)
        bill[task] = {label: dict(values) for label, values in counts.items()}
        for m in run.TASK[task]:
            t = grade.tensor(rows, pairs, m)
            assert counts[m]["n"] == t.size and counts[m]["correct"] == t.sum()
            if task == "read":
                u = columns[m.rsplit("-", 1)[0]]
                assert (t >= u).all() and counts[m]["repaired"] == (t - u).sum()
            columns[m] = t
    assert len(columns) == 20
    aux = dict(
        inputs=signatures,
        bill=bill,
        checksum={k: hashof(t.tolist()) for k, t in columns.items()},
        parity=study.parity(columns["plain"], columns["carry"]),
    )
    return {f"{size}/" + k: z for k, z in columns.items()}, aux


def aggregate(columns):
    assert len(columns) == 40
    means = {k: grade.summarize(t) for k, t in columns.items()}
    changed = {k: grade.measures(t)["changed"] for k, t in columns.items()}
    tests = study.bootstrap(changed, plan.SEED, plan.SAMPLES, plan.tests())
    flips = {}
    for d, lim in zip(tests["differences"], tests["coverage"]["0.975"]["limits"], strict=True):
        a, b = d["a"], d["b"]
        assert abs(d["mean"] - (means[a]["changed"] - means[b]["changed"])) < 1e-10
        x = columns[a] - columns[b]
        use = x[:, :, :2]
        other = x[:, :, 2:]
        both = (columns[a].prod(1) - columns[b].prod(1))[:, :2]

        def split(x):
            return [int((x == i).sum()) for i in (1, 0, -1)]

        flips[f"{a} over {b}"] = dict(affected=split(use), unaffected=split(other), paired=split(both))
        assert abs(both.mean() - d["mean"]) < 1e-10
        assert lim[0] <= d["mean"] + 1e-10 and d["mean"] - 1e-10 <= lim[1]
    return dict(scores=means, inference=tests, flips=flips)


def analyze(part):
    version = plan.verify()
    pairs = data.rows(part)
    bank = {}
    audit = {}
    for b in lock.SIZES:
        group, aux = evaluate(b, part, pairs)
        audit[str(b)] = aux
        bank.update(group)
    info = aggregate(bank)
    for k, z in info["scores"].items():
        print(part, k, *(round(100 * v, 2) for v in z.values()))
    test = info["inference"]
    for d, lim in zip(test["differences"], test["coverage"]["0.975"]["limits"], strict=True):
        print(d["a"], d["b"], *(round(100 * v, 2) for v in (d["mean"], *lim)), d["constant"])
    info.update(version=version, part=part, artifacts=audit, code=data.identity(__file__))
    destination = run.state.BASE / "analysis" / part / f"{hashof(info)}.json"
    commit(destination, info)
    print(destination)
    return info


def checks():
    from transformers import AutoTokenizer

    from . import entry_repair as repair

    rng = np.random.default_rng(17312)
    cube = {}
    for b in lock.SIZES:
        for m in lock.FIRST + run.WRITERS + run.READERS:
            cube[f"{b}/{m}"] = rng.integers(2, size=(60, 2, 4))
    cube["4/both"] = cube["4/plain"]
    result = aggregate(cube)
    assert len(result["flips"]) == result["inference"]["tests"] == 36
    assert result["flips"]["4/both over 4/plain"]["paired"] == [0, 120, 0]
    assert hashof(result)
    tok = AutoTokenizer.from_pretrained(data.model(4), local_files_only=True)
    for words in (("1", "12", "123"), ("Frost", "Frost Brown", "Bell", "Fries"), ("Frost", "", "Another")):
        options = [tuple(tok.encode(w, add_special_tokens=False)) for w in words if w]
        for target in options:

            def choose(prefix, eligible, target=target):
                return target[len(prefix)] if len(prefix) < len(target) else tok.eos_token_id

            out, nodes = repair.walk(options, (tok.eos_token_id,), choose)
            assert out == list(target)
            assert nodes == path_stats(tok, [w for w in words if w], out, "Example")[0]
    print("36 contrasts, 40 metrics, preservation and prefix checks passed", plan.verify())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=(*lock.SPLITS, "checks"))
    a = p.parse_args()
    if a.split == "checks":
        checks()
    else:
        analyze(a.split)
