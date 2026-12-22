"""Start, use and stop this run's vLLM workers.

A role (``patient``, ``judge``) is served by one or more workers, each pinned to one physical GPU with a memory share
taken from the config (``workers`` section). Requests are split across a role's workers and sent in chunks. A worker is
stopped only after its PID is matched against this run's own launch records (AGENTS.md: never stop other processes).
``boosted`` adds replicas of one role for a phase (the fidelity reads), on memory the idle roles free.
"""

import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ocd_bench.store import digest, read_json, write_json

STARTUP_SECONDS = 1200
REQUEST_TIMEOUT = 7200


def request(address: Path, job: dict[str, Any]) -> Any:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(REQUEST_TIMEOUT)
        client.connect(str(address))
        client.sendall((json.dumps(job, ensure_ascii=False) + "\n").encode())
        with client.makefile("rb") as stream:
            response = json.loads(stream.readline())
    if isinstance(response, dict) and "error" in response:
        raise RuntimeError(response["error"])
    return response


class Workers:
    """The vLLM workers of one run. ``placements`` maps a role to a list of {gpu, fraction}."""

    def __init__(self, config: dict[str, Any], run_dir: Path) -> None:
        self.placements = {role: [dict(p) for p in places] for role, places in config["workers"].items()}
        self.allowed = {int(g) for g in config["gpus"]}
        self.records = run_dir / "workers"
        # Unix socket paths are limited to 107 bytes: a short digest of the run folder names the socket folder.
        self.sockets = Path(config["paths"]["tmp"]) / "s" / digest(str(run_dir.resolve()))[:12]
        self.script = Path(config["repo"]) / "scripts" / "worker.sh"
        self.max_model_len = int(config["inference"]["max_model_len"])
        self.max_num_seqs = int(config["inference"]["max_num_seqs"])
        self.chunk = int(config["inference"]["chunk"])
        self.boost: dict[str, Any] | None = None  # inside ``boosted``: {role, free (roles stopped), base (replicas)}
        for role in self.placements.values():
            for place in role:
                if int(place["gpu"]) not in self.allowed:
                    raise ValueError(f"GPU {place['gpu']} is not in the allowed set {sorted(self.allowed)}")

    def address(self, role: str, index: int) -> Path:
        return self.sockets / f"{role}-{index}.sock"

    def info(self, role: str, index: int) -> dict[str, Any] | None:
        try:
            return request(self.address(role, index), {"op": "info"})
        except (FileNotFoundError, ConnectionRefusedError):
            return None

    @contextmanager
    def boosted(self, boost: dict[str, Any] | None) -> Iterator[None]:
        """Within the block, ``boost["role"]`` also has the ``boost["extra"]`` replicas. They start when the role is
        next used, after the ``boost["free"]`` roles are stopped to make room (those restart when next used after the
        block; using one inside the block is an error). An extra replica that fails to start is dropped and the base
        replicas carry on alone. On exit the extra replicas stop and the placements return."""
        if not boost or boost["role"] not in self.placements:
            yield
            return
        role, extra = boost["role"], [dict(p) for p in boost["extra"]]
        if any(int(p["gpu"]) not in self.allowed for p in extra):
            raise ValueError(f"boost GPUs must be in the allowed set {sorted(self.allowed)}")
        base = list(self.placements[role])
        self.placements[role] = base + extra
        self.boost = {"role": role, "free": [str(r) for r in boost["free"]], "base": len(base)}
        try:
            yield
        finally:
            for index in range(len(base), len(base) + len(extra)):
                self._stop_one(role, index)
            self.placements[role] = base
            self.boost = None

    def ensure(self, role: str, model: str) -> None:
        boost = self.boost
        if boost and role in boost["free"]:
            raise RuntimeError(f"role {role} is stopped while {boost['role']} is boosted")
        model = os.path.realpath(model)
        count = boost["base"] if boost and role == boost["role"] else len(self.placements[role])
        with ThreadPoolExecutor(count) as pool:
            list(pool.map(lambda i: self._ensure_one(role, i, model), range(count)))
        if count < len(self.placements[role]):
            self._ensure_extra(role, count, model)

    def _ensure_extra(self, role: str, base: int, model: str) -> None:
        assert self.boost is not None
        for name in self.boost["free"]:
            self.stop(name)
        try:
            for index in range(base, len(self.placements[role])):
                self._ensure_one(role, index, model)
        except (RuntimeError, TimeoutError) as error:  # optional replicas: the base ones carry on alone
            print(f"[workers] extra {role} replicas dropped: {error}", file=sys.stderr, flush=True)
            for index in range(base, len(self.placements[role])):
                self._stop_one(role, index)
            del self.placements[role][base:]

    def _ensure_one(self, role: str, index: int, model: str) -> None:
        info = self.info(role, index)
        if info and info["model"] == model:
            return
        if info:
            self._stop_one(role, index)
        address = self.address(role, index)
        address.parent.mkdir(parents=True, exist_ok=True)
        if address.exists():  # refused above, inside this run's private folder: a stale socket
            address.unlink()
        place = self.placements[role][index]
        log = self.records / f"{role}-{index}.{time.time_ns()}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        command = ["bash", str(self.script), "--model", model, "--socket", str(address)]
        command += ["--fraction", str(place["fraction"]), "--max-model-len", str(self.max_model_len)]
        command += ["--max-num-seqs", str(self.max_num_seqs)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(place["gpu"]))
        with log.open("w") as out:
            proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        write_json(log.with_suffix(".json"), {"pid": proc.pid, "role": role, "model": model, "gpu": place["gpu"]})
        deadline = time.monotonic() + STARTUP_SECONDS
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Worker {role}-{index} exited with {proc.returncode}; see {log}")
            info = self.info(role, index)
            if info:
                if info["model"] != model:
                    raise RuntimeError(f"Worker {role}-{index} serves an unexpected model")
                return
            time.sleep(2)
        raise TimeoutError(f"Worker {role}-{index} did not start; see {log}")

    def _stop_one(self, role: str, index: int) -> None:
        info = self.info(role, index)
        if info is None:
            return
        ours = [read_json(p) for p in self.records.glob(f"{role}-{index}.*.json")]
        if not any(r["pid"] == info["pid"] for r in ours):
            raise RuntimeError(f"Worker on {self.address(role, index)} was not started by this run")
        request(self.address(role, index), {"op": "end"})
        for _ in range(300):
            stat = Path(f"/proc/{info['pid']}/stat")
            if not stat.exists() or stat.read_text().split(") ", 1)[1][0] == "Z":
                return
            time.sleep(1)
        raise TimeoutError(f"Worker {info['pid']} has not shut down")

    def stop(self, role: str) -> None:
        for index in range(len(self.placements[role])):
            self._stop_one(role, index)

    def stop_all(self) -> None:
        for role in self.placements:
            self.stop(role)

    def generate(
        self,
        role: str,
        model: str,
        rows: list[dict[str, Any]],
        params: dict[str, Any],
        choices: list[str] | None = None,
        probs: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """``rows`` are {messages, seed}; returns one {text, finish, tokens, prompt_tokens} per row, in order.

        ``choices`` constrains the reply to one of the labels; ``probs`` (single-token labels) instead returns the
        normalized probability of each label as ``probs`` and the most probable one as ``text``.
        """
        model = os.path.realpath(model)
        self.ensure(role, model)
        replicas = len(self.placements[role])
        result: list[dict[str, Any] | None] = [None] * len(rows)

        def shard(index: int) -> None:
            positions = list(range(index, len(rows), replicas))
            for start in range(0, len(positions), self.chunk):
                part = positions[start : start + self.chunk]
                job = {"op": "generate", "model": model, "params": params, "choices": choices, "option_probs": probs}
                job["rows"] = [rows[p] for p in part]
                replies = request(self.address(role, index), job)
                if len(replies) != len(part):
                    raise RuntimeError("Incomplete batch from worker")
                for p, reply in zip(part, replies, strict=True):
                    result[p] = reply

        with ThreadPoolExecutor(replicas) as pool:
            list(pool.map(shard, range(replicas)))
        missing = [i for i, r in enumerate(result) if r is None]
        if missing:
            raise RuntimeError(f"{len(missing)} rows got no reply")
        return [r for r in result if r is not None]
