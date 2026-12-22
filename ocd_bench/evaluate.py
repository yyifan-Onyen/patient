"""Evaluate patient models on an OCD-Bench split (GOAL §2.4, §4.2, §4.3).

For every arm (model + prompt variant): K replies per side of every item plus K more on side a (for eta), the judge's
readings, per-pair records and the metrics with patient-bootstrap intervals. Results go to ``<runs>/<run>/<arm>/``; each
stage resumes from its chunk files. An arm given as ``replies: <folder>`` reads that evaluation's stored replies again
instead of sampling (GOAL §4.5(b): J_test on the PatientRSI rounds' development replies).
"""

from pathlib import Path
from typing import Any

from ocd_bench import bench, metrics, sampling
from ocd_bench.inference.client import Workers
from ocd_bench.store import cached, digest, read_jsonl, write_json, write_jsonl


def arm_dir(config: dict[str, Any], arm: str) -> Path:
    return Path(config["paths"]["runs"]) / config["run"] / arm


def write_answers(folder: Path, answers: dict[int, dict[str, str]]) -> None:
    """The judge's labels of every read reply (index into replies.jsonl); H_read takes J_train's labels from here."""
    write_jsonl(folder / "answers.jsonl", [{"reply": i, "answers": answers[i]} for i in sorted(answers)])


def collect(
    config: dict[str, Any],
    workers: Workers,
    model: str,
    variant: str,
    items: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    folder: Path,
    decoding: dict[str, Any],
    sides: tuple[str, ...] = ("a", "b", "a2"),
    fidelity: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, dict[str, str]]]:
    """Sample and read; returns (replies, per-item records, answers by reply index). With ``fidelity=False`` the
    fidelity reading is left out (the records' fidelity flags are then all False); the PatientRSI rollout reads it
    lazily for the replies its selection can reach."""
    chunk = int(config["inference"]["stage_chunk"])
    rows = sampling.patient_rows(items, cards, variant, int(config["k"]), sides, int(config["seed"]))
    replies = sampling.sample(workers, model, rows, decoding, folder / "replies", chunk)
    records, answers = read_replies(config, workers, items, cards, replies, folder, fidelity)
    return replies, records, answers


def read_replies(
    config: dict[str, Any],
    workers: Workers,
    items: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    replies: list[dict[str, Any]],
    folder: Path,
    fidelity: bool = True,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, str]]]:
    """The config's judge reads the replies with its reading plan; returns (per-item records, answers by reply)."""
    answers = read_answers(config, workers, items, cards, replies, folder, fidelity)
    return sampling.records(items, cards, replies, answers), answers


def read_answers(
    config: dict[str, Any],
    workers: Workers,
    items: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    replies: list[dict[str, Any]],
    folder: Path,
    fidelity: bool = True,
) -> dict[int, dict[str, str]]:
    """Classify each draw once, including when several comparisons share reference draws."""
    chunk = int(config["inference"]["stage_chunk"])
    by_id = {it["item_id"]: it for it in items}
    plan, judges = sampling.reading_plan(config)
    requests = sampling.reading_rows(by_id, cards, replies, plan)
    if not fidelity:
        requests = [r for r in requests if r["key"].split(":")[0] != "fidelity"]
    params, store = config["decoding"]["judge"], folder / "readings"
    metric = [r for r in requests if r["key"].split(":")[0] != "fidelity"]
    checks = [r for r in requests if r["key"].split(":")[0] == "fidelity"]
    boost = sampling.fidelity_boost(config, checks, metric)
    if boost:  # the fidelity reads last, with an extra 14B replica
        labels = sampling.read(workers, judges, metric, params, store, chunk)
        with workers.boosted(boost):
            labels += sampling.read(workers, judges, checks, params, store, chunk)
        requests = metric + checks
    else:
        labels = sampling.read(workers, judges, requests, params, store, chunk)
    return sampling.answers_by_reply(requests, labels)


def intervals(records: list[dict[str, Any]], threshold: float, rounds: int, seed: int) -> dict[str, Any]:
    """Patient-bootstrap 95% intervals of DA, OR, F, UC, PS_f and diff_f (all on the same resamples)."""
    return dict(metrics.bootstrap_standard(records, threshold, rounds, seed))


def summarize(records: list[dict[str, Any]], rounds: int, seed: int) -> dict[str, Any]:
    threshold = metrics.eta([r["ps_split"] for r in records if "ps_split" in r])
    summary = metrics.summarize(records, threshold)
    summary["ci95"] = intervals(records, threshold, rounds, seed)
    return summary


def failure_rates(records: list[dict[str, Any]]) -> dict[str, float]:
    """The four typical failures of GOAL §4.2 (3), as shares of bad-line replies (R1: of pairs)."""

    def bad_m(fam: str) -> list[float]:
        return [m for r in records if r["family"] == fam for m in r["m_b"]]

    r1 = [r for r in records if r["family"] == "R1"]
    return {
        "R5_reveals_after_judgment": metrics.share([m > 0 for m in bad_m("R5")]),
        "R7_never_asks_after_jargon": metrics.share([m == 0 for m in bad_m("R7")]),
        "R8_accepts_wrong_summary": metrics.share([m == 0 for m in bad_m("R8")]),
        "R1_same_facts_open_vs_closed": metrics.share(
            [sum(r["m_a"]) / len(r["m_a"]) == sum(r["m_b"]) / len(r["m_b"]) for r in r1]
        ),
    }


def evaluate_arm(config: dict[str, Any], workers: Workers, arm: str) -> dict[str, Any]:
    spec = config["arms"][arm]
    cards, items = bench.load(config, config["split"])
    folder = arm_dir(config, arm)
    inputs = {"arm": spec, "items": [it["item_id"] for it in items], "k": config["k"], "seed": config["seed"]}
    inputs["judge"] = config["judge"]
    inputs["readings"] = sampling.reading_plan(config)
    if "replies" in spec:  # GOAL §4.5(b): another evaluation's stored replies, read again by this config's judge
        replies = read_jsonl(Path(spec["replies"]) / "replies.jsonl")
        inputs["replies"] = digest(replies)
        # ``fidelity: false`` skips the fidelity reads (F is then not measured; DA, OR, PS do not use them)
        fidelity = bool(spec.get("fidelity", True))
        records, answers = read_replies(config, workers, items, cards, replies, folder, fidelity)
    else:
        replies, records, answers = collect(
            config, workers, spec["model"], spec["prompt"], items, cards, folder, config["decoding"]["eval"]
        )
    write_jsonl(folder / "replies.jsonl", replies)
    write_jsonl(folder / "records.jsonl", records)
    write_answers(folder, answers)
    inputs["records"] = digest(records)

    def compute() -> dict[str, Any]:
        summary = summarize(records, int(config["bootstrap"]), int(config["seed"]))
        summary["failures"] = failure_rates(records)
        return summary

    summary = cached(folder / "summary.json", inputs, compute)
    plan, judges = sampling.reading_plan(config)
    write_json(
        folder / "arm.json",
        {"arm": arm, **spec, "judge": config["judge"], "split": config["split"], "readings": plan, "judges": judges},
    )
    return summary


def evaluate(config: dict[str, Any], arms: list[str] | None = None) -> dict[str, Any]:
    run_dir = Path(config["paths"]["runs"]) / config["run"]
    workers = Workers(config, run_dir)
    out = {}
    try:
        for arm in arms or list(config["arms"]):
            out[arm] = evaluate_arm(config, workers, arm)
    finally:
        workers.stop_all()
    return out
