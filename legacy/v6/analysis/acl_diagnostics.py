"""Analyze training logs, preserving sampled responses as the experimental unit within each pair."""

from collections import Counter, defaultdict
from math import comb
from statistics import mean

import numpy as np

from ocd_bench.spec import NULL, direction
from ocd_bench.store import read_json, read_jsonl
from patientrsi.online import SINGLE, anchored_scores, prompt_order
from patientrsi.protocol import BATCH, CKPT, PAIRS, STEPS, schedule

from .acl_stats import locate


def homogeneous(vals, k):
    return sum(comb(n, k) for n in Counter(vals).values()) / comb(len(vals), k)


def binary_signal(r, k):
    if r["family"] not in ("R4", "R5", "R7", "R8"):
        raise ValueError(r["family"])
    return 1.0 - homogeneous(r["m_a"], k) * homogeneous(r["m_b"], k)


def binary_decomposition(record):
    """Decompose centered scores before case checks into within- and between-branch terms."""
    family = record["family"]
    if family not in ("R4", "R5", "R7", "R8"):
        raise ValueError(family)
    sign = direction(family)
    a = np.asarray(record["m_a"], float)
    b = np.asarray(record["m_b"], float)
    target_a, target_b = (a, 1 - b) if sign > 0 else (1 - a, b)
    p, q = target_a.mean(), target_b.mean()
    scores = np.asarray(anchored_scores({"family": family, "base_family": family}, record))
    within = np.r_[(target_a - p) * (1 + q) / 2, (target_b - q) * (1 + p) / 2]
    shift = np.repeat([(p - q) / 4, (q - p) / 4], len(a))
    assert np.allclose(scores - scores.mean(), within + shift)
    assert np.isclose(np.dot(within, shift), 0)
    only_shift = bool(np.any(shift) and not np.any(within))
    assert only_shift == (len(set(a) | set(b)) == 1)
    return only_shift


def varying_groups(records, method):
    """Fraction of TRL normalization groups with nonconstant assigned rewards."""
    status = []
    for record in records:
        vals = record["assigned"]
        k = len(record["m_a"])
        if len(vals) != k + len(record["m_b"]):
            raise ValueError("Reward count does not match the pair")
        groups = (vals[:k], vals[k:]) if method in (*SINGLE, "separate") else (vals,)
        status.extend(len(set(x)) > 1 for x in groups)
    return mean(status) if status else None


def raw_signal(records, method="paired"):
    cases = [r for r in records if r["family"] != "R0"]
    binary = [r for r in cases if r["family"] in ("R4", "R5", "R7", "R8")]
    rates = [len(set(r["u_a"] + r["u_b"])) > 1 for r in cases]
    revised = [len(set(anchored_scores({"family": r["family"], "base_family": r["family"]}, r))) > 1 for r in cases]
    for r in binary:
        for s, sign in (("a", 1), ("b", -1)):
            m = np.array(r["m_" + s])
            assert np.allclose(np.array(r["u_" + s]) - r["ps"], direction(r["family"]) * sign * (m - m.mean()) / 2)
    return dict(
        active=mean(rates),
        anchored=mean(revised),
        zero=1 - mean(rates),
        n=len(cases),
        binary_n=len(binary),
        binary_shift_only=mean(binary_decomposition(r) for r in binary) if binary else None,
        binary_by_k={str(k): mean(binary_signal(r, k) for r in binary) for k in (1, 2, 4, 8)},
        active_after=varying_groups(cases, method),
        active_controls=varying_groups((r for r in records if r["family"] == NULL), method),
    )


def policy_times(name):
    root, policy = locate(name)
    run = root / policy
    done = read_json(run / "done.json")
    state = read_json(CKPT.parent / root.name / policy / f"checkpoint-{STEPS}" / "trainer_state.json")
    assert state["global_step"] == state["max_steps"] == done["steps"] == STEPS
    assert done["replies"] == BATCH * STEPS
    logs = [r for r in state["log_history"] if "loss" in r]
    assert [r["step"] for r in logs] == list(range(1, STEPS + 1))
    if not np.isfinite([r["loss"] for r in logs]).all():
        raise ValueError("Nonfinite loss")
    if done["resumed"]:
        raise ValueError("Aggregate pre-interruption elapsed time from attempt logs first")
    out = dict(
        method=done["method"],
        seed=done["seed"],
        replies=done["replies"],
        steps=STEPS,
        startup=done["ready"] - done["start"],
        elapsed=done["total_seconds"],
        tokens=logs[-1].get("num_tokens"),
        peak=done["peak_gib"],
        generation=0.0,
        judging=0.0,
        offline_gen=0.0,
        offline_score=0.0,
    )
    if done["method"] == "dpo":
        d = root / "preferences"
        prep = [read_json(f)["result"] for f in d.glob("sample-*.json")]
        ratings = [read_json(f)["result"] for f in d.glob("checked-*.json")]
        assert sum(len(x["replies"]) for x in prep) == 32000
        assert sum(len(r["records"]) for r in ratings) == 2000
        out.update(
            offline_gen=sum(x["duration"] for x in prep),
            offline_score=sum(r["duration"] for r in ratings),
            preferences=len(read_jsonl(d / "pairs.jsonl")),
        )
    if (run / "draws").is_dir():
        expected = schedule(done["seed"], replace=done["method"] == "replace")[1]
        prompts, width = prompt_order(expected, done["method"])
        assert read_json(run / "schedule.json")["result"] == prompts
        assert len(prompts) * width == 32000
        records = []
        n = 0
        for step in range(STEPS):
            x = read_json(run / "draws" / f"{step:03}.json")
            assert len(x["replies"]) == len(x["reward"]) == BATCH
            assert [r["item_id"] for r in x["records"]] == [
                it["item_id"] for it in expected[step * PAIRS : (step + 1) * PAIRS]
            ]
            out["generation"] += x["generation"]
            # Asking who would have said a reply is part of scoring. Earlier runs have no such field.
            out["judging"] += x["judging"] + x.get("speaking", 0.0)
            for r in x["records"]:
                indices = r["replies_a"] + r["replies_b"]
                n += len(indices)
                records.append(dict(r, assigned=[x["reward"][i] for i in indices]))
        assert n == STEPS * BATCH
        out["signals"] = raw_signal(records, done["method"])
        out["mean_tokens"] = mean(r["completions/mean_length"] for r in logs)
    out["other_training"] = out["elapsed"] - out["startup"] - out["generation"] - out["judging"]
    return out


def continued_times(name, parent):
    """Times of a run that continues ``parent``: its own clock plus the parent's updates before the branch.

    The parent has no clock per update, so its optimization time is split in proportion to the number of updates.
    """
    (root, policy), (old, first_policy) = locate(name), locate(parent)
    done = read_json(root / policy / "done.json")
    first = done["origin"]["step"]
    if done["origin"]["name"] != first_policy or done["steps"] != STEPS:
        raise ValueError(f"{name} does not continue {parent}")
    before = policy_times(parent)
    early = [read_json(old / first_policy / "draws" / f"{i:03}.json") for i in range(first)]
    late = [read_json(root / policy / "draws" / f"{i:03}.json") for i in range(first, STEPS)]
    assert sum(len(x["replies"]) for x in early + late) == STEPS * BATCH
    startup = done["ready"] - done["start"]
    generation = sum(x["generation"] for x in late)
    judging = sum(x["judging"] + x.get("speaking", 0.0) for x in late)
    training = done["total_seconds"] - startup - generation - judging
    return dict(
        method=done["method"],
        seed=done["seed"],
        startup=startup + before["startup"],
        generation=generation + sum(x["generation"] for x in early),
        judging=judging + sum(x["judging"] for x in early),
        other_training=training + before["other_training"] * first / STEPS,
    )


def compare_inputs(seed, method="paired", first=0):
    runs = [root / policy for root, policy in (locate(f"{m}-{seed}") for m in (method, "vanilla"))]
    for i in range(first, STEPS):
        a, b = [read_json(run / "draws" / f"{i:03}.json") for run in runs]
        assert [(r["item_id"], r["side"], r["seed"], r["k"]) for r in a["replies"]] == [
            (r["item_id"], r["side"], r["seed"], r["k"]) for r in b["replies"]
        ]
    return seed


def error_counts(rows):
    out = defaultdict(Counter)
    for row in rows:
        f = row["family"]
        if f == NULL:
            continue
        category = "reversal" if row["ps"] < 0.5 else "tie" if row["ps"] == 0.5 else "correct"
        out[f][category] += 1
        if f in ("R4", "R5", "R7", "R8") and row["ps"] == 0.5 and len(set(row["m_a"] + row["m_b"])) == 1:
            out[f]["always" if row["m_a"][0] else "never"] += 1
    return {k: dict(v) for k, v in out.items()}
