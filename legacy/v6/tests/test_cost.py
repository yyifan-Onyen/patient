import json
import os

from analysis import cost


def test_rsi_rounds_prefer_timing_and_grpo_sums_generation_gaps(tmp_path):
    runs, ckpts = tmp_path / "runs", tmp_path / "ckpt"
    round1 = runs / "r" / "round-1"
    round1.mkdir(parents=True)
    (round1 / "items.json").write_text(json.dumps(["a", "b"]))
    (round1 / "timing.json").write_text(json.dumps({"seconds": {"rollout": 60.0, "sft": 30.0, "dev": 30.0}}))
    out = cost.describe(runs, ckpts, "r", k=8)
    assert out["replies"] == 32 and abs(out["gpu_hours"] - 2 * 120 / 3600) < 1e-9
    for g, when in ((0, 1000.0), (1, 1200.0), (2, 1500.0), (3, 4000.0)):  # 3: after a restart between jobs
        folder = runs / "g" / "grpo" / f"gen-{g:04d}"
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps({"replies": 640}))
        os.utime(folder / "summary.json", (when, when))
    out = cost.describe(runs, ckpts, "g")
    assert out["grpo"]["seconds_per_generation"] == [200.0, 300.0, 2500.0] and out["replies"] == 2560
    assert out["grpo"]["between_jobs"] == [2200.0] and out["grpo"]["seconds"] == 200 + 300 + 300 * 2  # median 300
