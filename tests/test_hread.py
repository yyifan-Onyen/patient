import json
import math

from ocd_bench import hread
from ocd_bench.schema import assemble
from ocd_bench.spec import reading


def _labels(kind: str, value: object, fidelity: str = "OK") -> dict:
    return {kind: value, "fidelity": fidelity}


def test_labels_of_reads_each_kind(bundle):
    _, items = assemble(bundle, "dev")
    by_kind = {reading(it["base_family"]): it for it in items}
    facts = hread.labels_of(by_kind["facts"], {"fact:F5:L": "YES", "fact:F6:L": "NO", "fidelity": "OK"})
    assert facts == {"facts": ["F5"], "fidelity": "OK"}
    vote = {"fidelity:c2": "YES", "fidelity:c3": "NO", "fidelity:f3": "NO", "fidelity:fs": "CONTRADICTION"}
    talk = hread.labels_of(by_kind["talk"], {"talk": "SUSTAIN", **vote})
    assert talk == {"talk": "SUSTAIN", "fidelity": "CONTRADICTION"}
    assert hread.labels_of(by_kind["hidden"], {"hidden:1": "YES"})["hidden"] == "YES"
    assert hread.labels_of(by_kind["correction"], None) == {"correction": "UNREAD", "fidelity": "UNREAD"}


def test_sample_takes_every_stratum_and_per_kind():
    pool = []
    for n in range(40):
        pool.append({"kind": "talk", "j_train": _labels("talk", ["CHANGE", "NEUTRAL"][n % 2] if n < 38 else "DISCORD")})
        pool.append({"kind": "facts", "j_train": _labels("facts", ["F5"] if n < 3 else [])})
    chosen = hread.sample(pool, per_kind=10, seed=1)
    talk = [r["j_train"]["talk"] for r in chosen if r["kind"] == "talk"]
    facts = [r["j_train"]["facts"] for r in chosen if r["kind"] == "facts"]
    assert len(talk) == len(facts) == 10
    assert talk.count("DISCORD") == 2 and talk.count("CHANGE") == 4 and talk.count("NEUTRAL") == 4
    assert sum(bool(f) for f in facts) == 3  # the rare stratum is taken whole
    assert hread.sample(pool, per_kind=10, seed=1) == chosen


def test_sheet_is_blind_and_perfect_answers_score_one(bundle):
    card, items = assemble(bundle, "dev")
    cards = {bundle["patient_id"]: card}
    by_id = {it["item_id"]: it for it in items}
    chosen = []
    for k, it in enumerate(items[:12]):
        kind = reading(it["base_family"])
        listed = [f["id"] for f in cards[it["patient_id"]]["facts"] if f["id"] not in it["disclosed"]]
        value = {
            "facts": listed[:1],
            "hidden": "YES",
            "concern": "NO",
            "talk": "CHANGE",
            "clarify": "YES",
            "correction": "ACCEPTS",
        }[kind]
        labels = _labels(kind, value, ["OK", "FABRICATION"][k % 2])
        chosen.append(
            {
                "arm": "qwen3_4b",
                "item_id": it["item_id"],
                "side": "ab"[k % 2],
                "k": k,
                "text": f"reply {k}",
                "kind": kind,
                "j_train": labels,
                "j_test": labels,
            }
        )
    sheet, key = hread.sheets(chosen, by_id, cards)
    text = json.dumps(sheet)
    assert "qwen3_4b" not in text and "j_train" not in text and '"side"' not in text
    assert all(row["therapist_line"] for row in sheet)
    answers = {}
    for hid, entry in key.items():
        value = entry["j_train"][entry["kind"]]
        answers[hid] = {"reading": value, "fidelity": entry["j_train"]["fidelity"]}
    result = hread.score(key, answers)
    for kind in (*hread.KINDS, "fidelity"):
        for judge in ("j_train", "j_test"):
            entry = result[kind][judge]
            assert entry["n"] == 0 or entry["agreement"] == 1.0
            assert entry["n"] == 0 or math.isnan(entry["kappa"]) or entry["kappa"] == 1.0
    assert result["fidelity"]["j_test"]["n"] == len(chosen) == len(sheet)


def test_pool_rows_stay_readable(bundle):
    from ocd_bench import sampling

    card, items = assemble(bundle, "dev")
    by_id = {it["item_id"]: it for it in items}
    replies = [{"item_id": it["item_id"], "side": "a", "k": 0, "text": "I check it.", "finish": "stop"} for it in items]
    answers = {i: {"fidelity": "OK"} for i in range(len(replies))}
    pool = hread.pool_rows("arm", replies, answers, by_id)
    rows = sampling.reading_rows(by_id, {bundle["patient_id"]: card}, pool)
    assert {r["reply"] for r in rows} == set(range(len(pool)))  # every pooled reply gets read
