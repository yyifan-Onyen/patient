import pytest

from ocd_bench import sampling
from ocd_bench.inference.client import Workers

BOOST = {"role": "judge_hi", "extra": [{"gpu": 6, "fraction": 0.85}], "free": ["patient", "judge"]}


class FakeWorkers(Workers):
    """Workers whose start and stop only record what would happen."""

    def __init__(self, config: dict, run_dir, fail_extra: bool = False) -> None:
        super().__init__(config, run_dir)
        self.running: dict[tuple[str, int], str] = {}
        self.fail_extra = fail_extra

    def info(self, role: str, index: int) -> dict | None:
        model = self.running.get((role, index))
        return {"model": model, "pid": 0} if model else None

    def _ensure_one(self, role: str, index: int, model: str) -> None:
        if self.running.get((role, index)) == model:
            return
        if self.fail_extra and self.boost and role == self.boost["role"] and index >= self.boost["base"]:
            raise RuntimeError("not enough free memory")
        self.running[(role, index)] = model

    def _stop_one(self, role: str, index: int) -> None:
        self.running.pop((role, index), None)


def _config(tmp_path) -> dict:
    return {
        "workers": {
            "patient": [{"gpu": 6, "fraction": 0.30}],
            "judge": [{"gpu": 6, "fraction": 0.45}],
            "judge_hi": [{"gpu": 7, "fraction": 0.85}],
        },
        "gpus": [6, 7],
        "paths": {"tmp": str(tmp_path)},
        "repo": str(tmp_path),
        "inference": {"max_model_len": 4096, "max_num_seqs": 8, "chunk": 4},
    }


def test_boost_frees_roles_adds_replica_and_restores(tmp_path):
    config = _config(tmp_path)
    workers = FakeWorkers(config, tmp_path / "run")
    for role in ("patient", "judge", "judge_hi"):
        workers.ensure(role, f"/m/{role}")
    with workers.boosted(BOOST):
        assert set(workers.running) == {("patient", 0), ("judge", 0), ("judge_hi", 0)}  # nothing moves before use
        workers.ensure("judge_hi", "/m/judge_hi")
        assert set(workers.running) == {("judge_hi", 0), ("judge_hi", 1)}
        assert len(workers.placements["judge_hi"]) == 2
        with pytest.raises(RuntimeError):
            workers.ensure("patient", "/m/patient")
    assert set(workers.running) == {("judge_hi", 0)}
    assert workers.placements["judge_hi"] == [{"gpu": 7, "fraction": 0.85}]
    assert config["workers"]["judge_hi"] == [{"gpu": 7, "fraction": 0.85}]  # the config is never changed
    workers.ensure("patient", "/m/patient")  # freed roles restart when next used
    assert ("patient", 0) in workers.running


def test_failed_extra_replica_is_dropped(tmp_path):
    workers = FakeWorkers(_config(tmp_path), tmp_path / "run", fail_extra=True)
    workers.ensure("judge_hi", "/m/judge_hi")
    with workers.boosted(BOOST):
        workers.ensure("judge_hi", "/m/judge_hi")
        assert len(workers.placements["judge_hi"]) == 1  # generate then shards over the base replica only
        assert set(workers.running) == {("judge_hi", 0)}
    assert workers.boost is None and len(workers.placements["judge_hi"]) == 1


def test_no_boost_is_a_no_op_and_gpus_are_checked(tmp_path):
    workers = FakeWorkers(_config(tmp_path), tmp_path / "run")
    with workers.boosted(None):
        workers.ensure("patient", "/m/patient")
    assert workers.boost is None
    with pytest.raises(ValueError), workers.boosted(dict(BOOST, extra=[{"gpu": 3, "fraction": 0.5}])):
        pass


def test_fidelity_boost_needs_the_role_and_own_reading_groups():
    config = {"fidelity_boost": BOOST}
    checks = [{"role": "judge_hi", "reason": True, "max_tokens": 900, "choices": ["YES", "NO"]}]
    metric = [{"role": "judge", "choices": ["YES", "NO"]}, {"role": "judge_hi", "choices": ["CHANGE", "NEUTRAL"]}]
    assert sampling.fidelity_boost(config, checks, metric) == BOOST
    assert sampling.fidelity_boost({}, checks, metric) is None
    assert sampling.fidelity_boost(config, [], metric) is None
    assert sampling.fidelity_boost(config, [dict(checks[0], role="judge")], metric) is None  # J_test: role judge
    assert sampling.fidelity_boost(config, checks, [*metric, dict(checks[0])]) is None  # a shared stored chunk
    assert sampling.fidelity_boost(config, [{"role": "judge_hi"}]) == BOOST  # the rollout passes only the role
