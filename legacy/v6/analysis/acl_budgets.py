"""Audit fixed-budget runs against saved TRL states, schedules, draws, and credited rewards."""

import argparse
from collections import Counter
from math import isclose, isfinite

from ocd_bench.readings import valid
from ocd_bench.sampling import row_seed
from ocd_bench.spec import NULL
from ocd_bench.store import file_digest, read_json, write_json
from patientrsi.evaluate import location, training_spec
from patientrsi.online import credit
from patientrsi.protocol import BATCH, CONFIG, EXP, PAIRS, ROOT, SEEDS, STEPS, K, schedule
from patientrsi.train import OFFLINE, budget

from .acl_diagnostics import policy_times
from .acl_tables import ABLATIONS, NAMES, fmt, row, table


def verify_common(name):
    manifest = training_spec(name)
    method, seed = manifest["method"], manifest["seed"]
    if manifest["config"] != CONFIG["_hash"]:
        earlier = read_json(ROOT / "initial-config.json")
        assert manifest["config"] == earlier["_hash"]
        for key in ("models", "bench", "decoding", "k"):
            assert earlier[key] == CONFIG[key]
        assert earlier["rsi"]["admission"] == CONFIG["rsi"]["admission"]
        assert earlier["experiment"] | {"micro": EXP["micro"]} == EXP
    final = location(name)
    saved = read_json(final / "adapter_config.json")
    assert saved["r"] == EXP["rank"] and saved["lora_alpha"] == EXP["alpha"]
    assert saved["lora_dropout"] == EXP["dropout"] and not saved["use_rslora"]
    done = read_json(ROOT / name / "done.json")
    assert all(done[k] == v for k, v in manifest.items())
    assert int(done["gpu"]) in CONFIG["gpus"]
    rows, accum = budget(method, done["micro"])
    assert rows * (2 if method == "dpo" else 1) == BATCH == done["replies"] / done["steps"]
    state = read_json(final / "trainer_state.json")
    assert state["global_step"] == state["max_steps"] == STEPS == done["steps"]
    steps = [d for d in state["log_history"] if "loss" in d]
    assert len(steps) == STEPS
    for i, rec in enumerate(steps):
        assert rec["step"] == i + 1 and isfinite(rec["loss"])
        assert isclose(rec["learning_rate"], EXP["lr"] * min(1, i / EXP["warmup"]), abs_tol=1e-10)
    return dict(
        method=method,
        seed=seed,
        replies=done["replies"],
        micro=done["micro"],
        accumulation=accum,
        hours=done["total_seconds"] / 3600,
        adapter_sha256=file_digest(final / "adapter_model.safetensors"),
    )


def verify_draws(name, info):
    seed, method = info["seed"], info["method"]
    items = schedule(seed, replace=method == "replace")[1]
    assert len({r["item_id"] for r in items}) == PAIRS * STEPS
    family_counts = Counter(r["family"] for r in items)
    assert family_counts[NULL] == (0 if method == "replace" else EXP["nulls"])
    if method == "replace":
        reference = schedule(seed)[1]
        assert all((a == b) == (a["family"] != NULL) for a, b in zip(reference, items, strict=True))
    total = 0
    changes = Counter()
    for step in range(STEPS):
        raw = read_json(ROOT / name / "draws" / f"{step:03}.json")
        rows = raw["replies"]
        assert len(rows) == len(raw["reward"]) == BATCH
        values = []
        for item, rec in zip(items[step * PAIRS : (step + 1) * PAIRS], raw["records"], strict=True):
            assert rec["item_id"] == item["item_id"]
            for side in ("a", "b"):
                for j, i in enumerate(rec["replies_" + side]):
                    r = rows[i]
                    assert (r["item_id"], r["k"], r["side"]) == (item["item_id"], j, side)
                    assert r["seed"] == row_seed(seed, r["item_id"], side, j)
                assert len(rec["replies_" + side]) == K
            assigned = credit(method, item, rec, rows, raw["quality"])
            values.extend(assigned)
            if method == "paired" and item["family"] != NULL:
                before = rec["u_a"] + rec["u_b"]
                indices = rec["replies_a"] + rec["replies_b"]
                valid_only = [x if valid(rows[i]) else 0 for x, i in zip(before, indices, strict=True)]
                assert valid_only == credit("no_veto", item, rec, rows)
                key = "".join("1" if len(set(x)) > 1 else "0" for x in (before, valid_only, assigned))
                changes[key] += 1
        assert values == raw["reward"] and all(0 <= x <= 1 for x in values)
        total += len(values)
    assert total == info["replies"]
    out = dict(replayed=total, counts=dict(family_counts))
    if method == "paired":
        assert sum(changes.values()) == sum(v for k, v in family_counts.items() if k != NULL)
        out["varying_raw_valid_checked"] = dict(changes)
    return out


def validate(name):
    output = verify_common(name)
    if output["method"] not in OFFLINE:
        output.update(verify_draws(name, output))
    write_json(ROOT / "verification/training" / (name + ".json"), output)
    print(name, output["replies"], output.get("replayed", 0), round(output["hours"], 3), flush=True)
    return output


def full_report():
    names = [f"{arm}-{s}" for arm in ("sft", "dpo", "vanilla", "anchor") for s in SEEDS]
    names.extend(f"{m}-{SEEDS[0]}" for m in ABLATIONS if m != "anchor")
    results = {name: validate(name) for name in names}
    assert len(results) == 19 and sum(v.get("replayed", 0) for v in results.values()) == 416000
    labels = NAMES | {"anchor": "Revised rule", "paired": "Initial rule"}
    body = []
    for m in ("vanilla", *ABLATIONS):
        data = policy_times(f"{m}-{SEEDS[0]}")
        signal = data["signals"]
        assert signal["n"] == (2000 if m == "replace" else 1600)
        cells = [
            labels[m],
            str(signal["n"]),
            fmt(signal["active_after"]),
            "--" if m == "replace" else fmt(signal["active_controls"]),
            f"{data['elapsed'] / 3600:.2f}",
        ]
        body.append(row(cells))
    table(
        "signal",
        r"Training seed 20261207. Number of contrasts, percentage of normalization groups with "
        r"unequal final rewards for contrasts and null pairs, and elapsed policy GPU hours.",
        "lrrrr",
        ["Setting", "Pairs", "Dir.", "Null", "Hours"],
        body,
        space=2.6,
        pos=None,
    )
    hours = sum(r["hours"] for r in results.values())
    write_json(ROOT / "summary/budgets.json", dict(runs=results, total_policy_hours=hours))
    print("Total policy hours across 19 full training runs", hours)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*")
    args = p.parse_args()
    if args.names:
        for name in args.names:
            validate(name)
    else:
        full_report()
