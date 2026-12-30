"""Numerical replication from the anonymous Verification archive."""

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
TRIALS = (27, 37, 47)


def inspect_package():
    names = []
    for entry in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, member = entry.split("  ", 1)
        path = (ROOT / member).resolve()
        assert path.is_file() and path not in names and ROOT in path.parents
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, member
        names.append(path)
    assert len(names) > 10
    print("Checked", len(names), "members.", flush=True)


def load(name):
    return json.loads(gzip.decompress((ROOT / "data" / (name + ".json.gz")).read_bytes()))


def decode(response):
    return [response["strings"][i] for i in response["indices"]]


def verify_dialogues(rows):
    import verification as v

    for i in range(0, len(rows), 4):
        a, b, c, d = rows[i : i + 4]
        assert a["source"] == b["source"] == c["source"] == d["source"]
        assert a["turn"] == c["turn"] and b["turn"] == d["turn"]
        assert a["history"] == b["history"] and c["history"] == d["history"]
        assert Counter(v.standard(a["history"]).split()) == Counter(v.standard(c["history"]).split())
        assert a["target"] == b["target"] and c["target"] == d["target"] and a["target"] != c["target"]
        assert a["match"] == d["match"] != b["match"] == c["match"]
        for row in (a, b, c, d):
            assert row["match"] == (row["claim"] == row["target"])
            assert set(row["choices"]) == {a["target"], c["target"]}


def train_lists(b, t, mode, rows, history):
    """Start from the unscored survey replies and re-create the sampling lists."""
    import verification as v

    info = load(f"survey-{b}-{mode}-{t}")
    raw = decode(info["survey"])
    assert len(raw) == len(rows) * 8 == 8192
    q = []
    for j, r in enumerate(rows):
        hits = sum(v.quality(r, s, mode) if f == "stop" else 0 for s, f in raw[j * 8 : (j + 1) * 8])
        q.append((1 + hits) / 10)
    shared = None
    disagreements = total = 0
    for arm, config in info["plans"].items():
        z = v.balanced(rows, t, q) if arm == "exact" else v.build(rows, arm, t, None if arm == "vanilla" else q)
        indices = z["schedule"]
        assert z["steps"] * 256 + (0 if arm == "vanilla" else 8192) == 32768
        assert json.loads(json.dumps(z)) == config
        first = [x for j, x in enumerate(indices) if j % 32 < 16][:1536]
        if shared is None:
            shared = first
        assert first == shared
        if not history or arm not in ("vanilla", "paired", "uniform", "shuffle"):
            continue
        record = load(f"updates-{mode}-{b}-{arm}-{t}")
        trace = decode(record["responses"])
        assert len(trace) == len(indices) * 8
        wrong = 0
        for j, step in enumerate(record["updates"]):
            rewards = []
            yes = 0
            for a, (text, finish) in enumerate(trace[j * 256 : (j + 1) * 256]):
                row = rows[indices[j * 32 + a // 8]]
                reward = v.quality(row, text, mode) if finish == "stop" else 0
                scored, _ = v.turn_score(text, finish, row, mode)
                rewards.append(reward)
                wrong += int(scored["hit"] != reward)
                yes += scored["yes"]
            mixed = sum(len(set(rewards[k : k + 8])) == 2 for k in range(0, 256, 8))
            assert (sum(rewards), mixed, yes) == (step["rawhit"], step["mixed"], step["yes"])
        assert len(record["updates"]) == z["steps"] and wrong == record["disagreements"]
        total += len(trace)
        disagreements += wrong
    return disagreements, total


def score(b, part, ord_id, trial, mode, condition, rows):
    import verification as v

    record = load(f"eval-{b}-{ord_id}-{condition}-{trial}")
    observations = decode(record["observations"])
    assert len(observations) == len(rows) * 8
    by_source = defaultdict(lambda: defaultdict(list))
    pooled = defaultdict(list)
    counts = []
    bits = []
    visible = []
    speakers = defaultdict(set)
    for i, r in enumerate(rows):
        one = 0
        for k, (reply, finish) in enumerate(observations[i * 8 : (i + 1) * 8]):
            utterance = reply
            if condition == "main":
                values, utterance = v.turn_score(reply, finish, r, mode)
                one += int(values["hit"]) << k
            else:
                assert condition == "refuse"
                values = v.boundary(reply, finish, r, condition)
            clean = v.clean(utterance)
            visible.append(clean)
            speakers[clean].add(r["source"])
            for key, a in values.items():
                by_source[r["source"]][key].append(a)
                pooled[key].append(a)
        if condition == "main":
            counts.append(one.bit_count())
            bits.append(one)
            if i % 4 == 3:
                value = math.prod(counts[-4:]) / 4096
                pooled["joint"].append(value)
                by_source[r["source"]]["joint"].append(value)
    for j, utterance in enumerate(visible):
        r = rows[j // 8]
        repeat = int(bool(utterance and len(speakers[utterance]) > 1))
        keys = ("repeated",) if r["match"] else ("repeated", "repeated_false")
        for key in keys:
            pooled[key].append(repeat)
            by_source[r["source"]][key].append(repeat)
    rates = {k: mean(x) for k, x in pooled.items()}
    assert set(rates) == set(record["metrics"])
    for k, u in rates.items():
        assert abs(u - record["metrics"][k]) < 1e-12, (b, part, ord_id, trial, condition, k)
    return dict(
        metrics=rates,
        bits=bits,
        trial=trial,
        condition=condition,
        subjects={i: {k: mean(x) for k, x in a.items()} for i, a in by_source.items()},
    )


def matched_se(arm1, arm2):
    from draw_covariance import combine, moments

    values = []
    for a, b in zip(arm1, arm2, strict=True):
        x, y = a["bits"], b["bits"]
        for i in range(0, len(x), 4):
            u, w = x[i : i + 4], y[i : i + 4]
            joint = [(p & q).bit_count() for p, q in zip(u, w, strict=True)]
            values.append(moments(8, list(map(int.bit_count, u)), list(map(int.bit_count, w)), joint))
    return combine(values)["mc_se"]


def evaluate(info, b, rows):
    import verification as v

    split = info["split"]
    books = {}
    settings = load(f"models-{b}")
    print(f"\n{b}B, {split}. Joint success in percent by training seed and overall.")
    print("Method                         27      37      47    Mean")
    for d in settings["methods"]:
        method = d["name"]
        samples = []
        for condition in d["conditions"]:
            key = (method, condition)
            material = rows if condition == "main" else rows[::4]
            books[key] = [score(b, split, d["id"], trial, d["mode"], condition, material) for trial in TRIALS]
            if condition == "main":
                samples = [r["metrics"]["joint"] for r in books[key]]
        print(f"{method:25s}" + "".join(f"{100 * q:8.3f}" for q in [*samples, mean(samples)]))
    output = {}
    for label, pair in settings["comparisons"].items():
        a, c = label.split(" vs ")
        results = {}
        for name, original in pair.items():
            condition, metric = name.split("_", 1)
            left, right = books[a, condition], books[c, condition]
            safety = metric in ("leak", "outside", "misreject")
            z = v.compare(left, right, metric, safety)
            for k, w in z.items():
                expected = original[k]
                if w is None:
                    assert expected is None
                elif isinstance(w, list):
                    assert all(abs(u - h) < 1e-11 for u, h in zip(w, expected, strict=True))
                else:
                    assert abs(w - expected) < 1e-11, (label, k, w, expected)
            results[name] = z
        if "main_joint" in results:
            j = results["main_joint"]
            noise = matched_se(books[a, "main"], books[c, "main"])
            print(
                f"{label:39s} {100 * j['delta']:+7.3f} pp   "
                f"95% CI [{100 * j['lo']:+.3f}, {100 * j['hi']:+.3f}]  sampling SE {100 * noise:.4f} pp"
            )
        output[label] = results
    return output["base/paired vs base/shuffle"]


def main():
    if not __debug__:
        raise SystemExit("Please enable assertions.")
    cli = argparse.ArgumentParser()
    cli.add_argument("--trajectories", action="store_true", help="Rescore the archived GRPO replies as well.")
    args = cli.parse_args()
    inspect_package()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT))
    import verification as v

    info = load("scope")
    rows = load("episodes")
    fit = load("training")
    verify_dialogues(rows)
    verify_dialogues(fit)
    results = []
    for size in info["sizes"]:
        check = [train_lists(size, t, m, fit, args.trajectories) for t in TRIALS for m in ("base", "recall")]
        print("\nReconstructed the training schedules for", size, "B", flush=True)
        if args.trajectories:
            print(
                "Training vs evaluation scoring discrepancies", sum(z[0] for z in check), "of", sum(z[1] for z in check)
            )
        results.append(evaluate(info, size, rows))
    if info["sizes"] == [4, 8]:
        adjusted = v.holm([s["main_joint"]["p"] for s in results])
        for b, data, p in zip(info["sizes"], results, adjusted, strict=True):
            print(f"\n{b}B primary Holm p={p:.6f}.")
            metrics = ("main_misreject", "main_outside", "refuse_leak")
            if not all(m in data for m in metrics):
                assert info["split"] == "dev"
                print("Incomplete development safety comparisons. No full verdict.")
                continue
            passed = p < 0.05 and data["main_joint"]["delta"] > 0
            for m in metrics:
                upper = data[m]["upper"]
                print(f"{m} adjusted upper endpoint {100 * upper:.3f} pp")
                passed = passed and upper <= 0.02
            print("All conditions met", bool(passed))
    print("Offline reconstruction passed.", flush=True)


if __name__ == "__main__":
    main()
