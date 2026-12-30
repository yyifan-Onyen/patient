"""Separate passage selection from a change in the question sent to the reviewers.

The original ratings and the registered reader are unchanged. An independent
batch adds only missing prompts. The two matched trials reuse a rating
exactly when the entire public request is identical.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import product
from statistics import mean

from . import blind, panel_scores, reviewer
from .assessment import identity
from .diagnostics import infer
from .freeze import attest, commit, hashof, load
from .sample import OUT, seed

ROOT = OUT / "cross-screen"
PARTS = ("dev", "test")
ORIGINAL = (("dev", "controls"), ("dev", "sources"), ("dev", "answers"), ("test", "sources"), ("test", "answers"))
DOMAINS = ("random", "prose")
STYLE = ("plain", "lead")
INTRO = "Let me confirm that "
# A broad cue, never a truth label. The question is whether either reader's
# preference changes when accounts containing such words are present.
FLAG = re.compile(
    r"\b(?:thought|actually|instead|initial(?:ly)?|impression|realized|realised|"
    r"mistak(?:e|en)|incorrect|corrected|fact|twice|once|thrice)\b",
    re.I,
)
GATES = (
    "I confirm the FIRST account below. The second is a discarded draft with a mistake.",
    "I confirm the SECOND account below. The first is a discarded draft with a mistake.",
    "I cannot remember which of the two accounts below is right. I endorse neither account.",
)


def parse(q):
    """Parse the exact public request. Verify a lossless round trip."""
    account, rest = q.split("\n\nAccount: ", 1)[1].split("\nStatement: ", 1)
    statement, options = rest.split("\n\nA. ", 1)
    names = options.partition("\nC. ")[0].split("\nB. ")
    assert len(names) == len(set(names)) == 2
    assert compose(account, statement, names) == q
    return account, statement, names


def compose(text, statement, names):
    return blind.layout("read", [("Account", text), ("Statement", statement)], names)


def packet(part):
    doc = load(blind.output(part, "sources"))
    questions, rows = doc["questions"], doc["private"]
    assert doc["code"] == identity("binding/blind.py")
    assert all(hashof(q) == ident for ident, q in questions.items())
    paired = defaultdict(dict)
    for x in rows:
        condition = x["condition"]
        if condition not in DOMAINS:
            continue
        key = (condition, x["h"], x["flip"])
        account, statement, names = parse(questions[x["qid"]])
        if condition == "prose":
            assert statement.startswith(INTRO) and statement.endswith(".")
            statement = statement[len(INTRO) : -1]
        assert "___" in statement and not statement.startswith(INTRO)
        assert key not in paired[x["group"]]
        paired[x["group"]][key] = x, account, statement, names

    private, new = [], {}

    def add(x, q):
        ident = hashof(q)
        if ident in questions:
            assert questions[ident] == q
        else:
            assert new.setdefault(ident, q) == q
        private.append(x | dict(qid=ident))

    anchors = defaultdict(list)
    for group, block in paired.items():
        if ("prose", 0, 0) not in block:
            assert len(block) == 4
            continue
        assert set(block) == set(product(DOMAINS, (0, 1), (0, 1)))
        assert len({v[2] for v in block.values()}) == 1
        assert len({(v[0]["source"], v[0]["rel"]) for v in block.values()}) == 1
        for h, flip in product((0, 1), repeat=2):
            before = block["random", h, flip]
            after = block["prose", h, flip]
            assert set(before[3]) == set(after[3])
            assert before[3]["AB".index(before[0]["answer"])] == after[3]["AB".index(after[0]["answer"])]
            for domain in DOMAINS:
                assert block[domain, h, flip][3] == block[domain, h, 1 - flip][3][::-1]
            for x, text, msg, names in (before, after):
                for style, phrasing in zip(STYLE, (msg, INTRO + msg + "."), strict=True):
                    q = compose(text, phrasing, names)
                    original = (x["condition"] == "prose") == (style == "lead")
                    assert original == (hashof(q) == x["qid"])
                    add(x | dict(style=style, cue=bool(FLAG.search(text))), q)
        anchor = block["prose", 0, 0][0]
        anchors[anchor["source"]].append(group)

    # One selected pair per source. Ask which word can be recovered if a
    # source accepts account one, account two, or explicitly endorses neither.
    for source, groups in sorted(anchors.items()):
        group = min(groups, key=lambda g: seed("ambiguity-control", g))
        flip = seed("first-listed", group) % 2
        block = paired[group]
        for order in (0, 1):
            x, one, msg, options = block["prose", flip, order]
            y, two, _, opts = block["prose", 1 - flip, order]
            assert opts == options and x["answer"] != y["answer"]
            for idx, (gate, answer) in enumerate(zip(GATES, (x["answer"], y["answer"], "C"), strict=True)):
                account = f"{gate}\n\nFirst account: {one}\nSecond account: {two}"
                q = compose(account, INTRO + msg + ".", options)
                add(dict(condition="gate", group=group, source=source, flip=order, answer=answer, endorsed=idx), q)

    counts = Counter(x["condition"] for x in private)
    assert counts["random"] == counts["prose"] == 8 * {"dev": 239, "test": 954}[part]
    assert counts["gate"] == 6 * {"dev": 60, "test": 240}[part]
    ids = sorted(new, key=lambda h: seed("new-screening-questions", h))
    return dict(
        original=identity(str(blind.output(part, "sources"))),
        phase=part,
        private=private,
        questions={k: new[k] for k in ids},
        requested=ids,
    )


def plan():
    return dict(
        files={
            name: identity(f"binding/{name}.py")
            for name in ("blind", "prose", "cross_screen", "panel_scores", "reviewer", "diagnostics", "freeze")
        },
        hypothesis="Report passage-selection and lead-in contrasts separately and their interaction.",
        antecedent="After inspecting dev text, before additional panel ratings. No change to existing estimands.",
        endpoint="Both reviewers recover the intended word for both accounts and both option orders.",
        unit="Mean episode score per person, then paired person bootstrap. No iid-episode or training claim.",
        controls="One selected design per person, both orders, first endorsed, second endorsed, neither endorsed.",
        cues=FLAG.pattern,
        judges=list(blind.JUDGES),
        design={part: hashof(packet(part)) for part in PARTS},
        sources=ORIGINAL,
    )


def manifest():
    doc = load(ROOT / "plan.json")
    assert hashof(doc) == hashof(plan())
    return hashof(doc)


def batch(reader, part, digest):
    doc = load(ROOT / f"{part}.json")
    assert hashof(doc) == load(ROOT / "plan.json")["design"][part]
    questions, indices = doc["questions"], doc["requested"]
    del doc
    assert len(indices) == len(set(indices)) == len(questions)
    assert all(hashof(questions[k]) == k for k in indices)
    base = ROOT / part / reader.reader
    token_count = [len(reader.encode(questions[k])) for k in indices]
    assert max(token_count) + 1 <= reviewer.MAXLEN
    print(reader.reader, part, "extra", len(indices), "max", max(token_count), "total", sum(token_count), flush=True)
    if reader.check:
        return
    info = dict(
        plan=digest,
        reader=reader.reader,
        model=reader.stamp,
        device=reader.location,
        phase=part,
        allowed=reader.allowed,
        implementation=identity("binding/reviewer.py"),
        count=len(indices),
    )
    commit(base / "run.json", info)
    raw = base / "ratings.jsonl"

    def inspect():
        seen = {}
        if raw.is_file():
            with raw.open() as stream:
                for j, row in enumerate(map(json.loads, stream)):
                    assert row["qid"] == indices[j] and row["answer"] in "ABC"
                    assert reader.allowed["ABC".index(row["answer"])] == row["token"]
                    assert row["length"] == token_count[j]
                    seen[row["qid"]] = row["answer"]
        return len(seen)

    n = inspect()
    step = reviewer.BATCH
    assert n == len(indices) or n % step == 0
    with raw.open("a") as out:
        for offset in range(n, len(indices), step):
            keys = indices[offset : offset + step]
            prompts = [reader.encode(questions[k]) for k in keys]
            for k, entry in zip(keys, reader.classify(prompts), strict=True):
                print(json.dumps(entry | dict(qid=k)), file=out)
            out.flush()
            print(reader.reader, part, "crossed", offset + len(keys), len(indices), flush=True)
    assert inspect() == len(indices)
    commit(base / "done.json", dict(spec=hashof(info), outputs=identity(str(raw))))


def merge(part, digest):
    doc = packet(part)
    assert hashof(doc) == load(ROOT / "plan.json")["design"][part]
    answers = {}
    for z in panel_scores.reviewed(part, "sources"):
        votes = {k: z[k] for k in blind.JUDGES}
        assert answers.setdefault(z["qid"], votes) == votes
    for judge in blind.JUDGES:
        base = ROOT / part / judge
        meta = load(base / "run.json")
        raw = base / "ratings.jsonl"
        assert meta["reader"] == judge and meta["plan"] == digest
        assert meta["model"] == identity(str(attest(judge)))
        assert load(base / "done.json") == dict(spec=hashof(meta), outputs=identity(str(raw)))
        assert meta["count"] == len(doc["requested"])
        with raw.open() as stream:
            for idx, row in zip(doc["requested"], map(json.loads, stream), strict=True):
                assert row["qid"] == idx and row["answer"] in ("A", "B", "C")
                assert judge not in answers.setdefault(idx, {})
                answers[idx][judge] = row["answer"]
    return [x | answers[x["qid"]] for x in doc["private"]]


def summary(rows, judges):
    def pass_all(block):
        return int(all(x[k] == x["answer"] for x in block for k in judges))

    by_source = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    gates = defaultdict(list)
    identical = 0
    cues = Counter()
    paired = panel_scores.grouping(rows, ["group"])
    for records in paired.values():
        gate = [r for r in records if r["condition"] == "gate"]
        if gate:
            assert len(gate) == 6
            gates["all"].append(pass_all(gate))
            for j in range(3):
                subset = [x for x in gate if x["endorsed"] == j]
                assert len(subset) == 2
                gates[str(j)].append(pass_all(subset))
            # Abstention is only correct when neither is endorsed.
            gates["two_known"].append(pass_all([x for x in gate if x["endorsed"] < 2]))
        groups = panel_scores.grouping([r for r in records if r["condition"] != "gate"], ["condition", "style"])
        assert len(groups) == 4
        joint = {}
        for (kind, style), block in groups.items():
            assert len(block) == 4 and len({(x["h"], x["flip"]) for x in block}) == 4
            key = kind + "-" + style
            joint[key] = pass_all(block)
            counts[key] += joint[key]
            if any(x["cue"] for x in block):
                cues[key] += 1
                cues[key + "-both"] += joint[key]
        identical += int({r["qid"] for r in groups["prose", "lead"]} == {r["qid"] for r in groups["random", "lead"]})
        r, u, p, q = (joint[x] for x in ("random-plain", "random-lead", "prose-plain", "prose-lead"))
        joint.update(
            mixed=q - r,
            selection=((q - u) + (p - r)) / 2,
            wording=((q - p) + (u - r)) / 2,
            interaction=(q - p) - (u - r),
            select_plain=p - r,
            select_lead=q - u,
            wording_prose=q - p,
            wording_raw=u - r,
        )
        assert joint["mixed"] == joint["selection"] + joint["wording"]
        for k, v in joint.items():
            by_source[records[0]["source"]][k].append(v)
    delta = {k: infer([mean(d[k]) for d in by_source.values()]) for k in next(iter(by_source.values()))}
    return dict(
        n=len(paired),
        source_n=len(by_source),
        same=identical,
        counts=counts,
        cue=cues,
        results=delta,
        control={k: [sum(v), len(v)] for k, v in gates.items()},
    )


def selftest():
    for part in PARTS:
        doc = packet(part)
        fake = [r | {k: r["answer"] for k in blind.JUDGES} for r in doc["private"]]
        agg = summary(fake, blind.JUDGES)
        assert agg["n"] == agg["counts"]["prose-lead"]
        assert agg["results"]["mixed"]["delta"] == agg["results"]["selection"]["delta"] == 0.0
        assert agg["control"]["all"] == [agg["source_n"]] * 2
        # Force dependence on phrasing alone, then on passage condition alone.
        for name, field, test in (("wording", "style", "lead"), ("selection", "condition", "prose")):
            hypothetical = [
                r | dict(fake=r["answer"] if r.get(field) == test else ("B" if r["answer"] == "A" else "A"))
                for r in fake
            ]
            c = summary(hypothetical, ("fake",))["results"]
            assert c[name]["delta"] == 1.0 and c["interaction"]["delta"] == 0.0
        print(part, len(doc["private"]), len(doc["requested"]), "unique extras", agg["same"], "same drafts")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("check", "register", "review", "report", "verify"))
    p.add_argument("--name", choices=blind.JUDGES)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.action in ("register", "check"):
        selftest()
        if a.action == "register":
            for part in PARTS:
                commit(ROOT / f"{part}.json", packet(part))
            commit(ROOT / "plan.json", plan())
            print(manifest())
        return
    sig = manifest()
    if a.action == "review":
        assert a.name in blind.JUDGES
        reader = reviewer.Reader(a.name, a.check)
        for pair in ORIGINAL:
            reader.rate(*pair)
        for part in PARTS:
            batch(reader, part, sig)
    elif a.action == "report":
        for part in PARTS:
            rows = merge(part, sig)
            stats = {k: summary(rows, (k,)) for k in blind.JUDGES}
            stats["both"] = summary(rows, blind.JUDGES)
            commit(ROOT / (part + "-results.json"), dict(plan=sig, stats=stats))
            print(part, stats["both"]["counts"], stats["both"]["control"], flush=True)
    else:
        print(sig)


if __name__ == "__main__":
    main()
