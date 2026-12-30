import json
import math

from analysis import compare
from ocd_bench import metrics
from ocd_bench.spec import FAMILIES, NULL


def _records(shift: float, n_patients: int = 12) -> list[dict]:
    out = []
    for p in range(n_patients):
        for fid in (*FAMILIES, NULL):
            ps = 0.5 if fid == NULL else 0.55 + shift + 0.01 * (p % 3)
            out.append({"patient_id": f"p{p}", "family": fid, "ps": ps, "faithful": [True, p % 4 != 0]})
    return out


def test_paired_matches_metrics_and_detects_a_shift():
    a, b = _records(0.1), _records(0.0)
    out = compare.paired(a, b, eta_a=0.1, eta_b=0.1, rounds=500, seed=1)
    assert math.isclose(out["DA"]["diff"], metrics.da(a) - metrics.da(b))
    assert out["DA"]["ci95"][0] > 0 and out["DA"]["p"] <= 1 / 500 + 1e-12
    same = compare.paired(a, a, eta_a=0.1, eta_b=0.1, rounds=200, seed=1)
    assert same["DA"]["diff"] == 0 and same["DA"]["p"] == 1.0 and same["F"]["diff"] == 0


def test_holm():
    adjusted = compare.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert math.isclose(adjusted["x"], 0.03) and math.isclose(adjusted["z"], 0.06) and math.isclose(adjusted["y"], 0.06)


def test_compare_reads_run_folders(tmp_path):
    for arm, shift in (("patientrsi", 0.1), ("sft", 0.0), ("grpo", 0.05)):
        (tmp_path / arm).mkdir()
        (tmp_path / arm / "records.jsonl").write_text("\n".join(json.dumps(r) for r in _records(shift)) + "\n")
        (tmp_path / arm / "summary.json").write_text(json.dumps({"result": {"eta": 0.1}}))
    out = compare.compare(tmp_path, "patientrsi", ["sft", "grpo"], rounds=200, seed=0)
    assert out["sft"]["DA"]["diff"] > out["grpo"]["DA"]["diff"] > 0
    assert out["sft"]["DA"]["p_holm"] >= out["sft"]["DA"]["p"]
