import sys
import tempfile
from pathlib import Path

import pytest

from ocd_bench.inference.client import Workers

STUB = """
import json, os, socket, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(args["--socket"])
server.listen()
while True:
    link, _ = server.accept()
    with link, link.makefile("rwb") as stream:
        job = json.loads(stream.readline())
        if job["op"] == "generate":
            out = [{"text": r["messages"], "gpu": os.environ["CUDA_VISIBLE_DEVICES"]} for r in job["rows"]]
        else:
            out = {"model": args["--model"], "pid": os.getpid()}
        stream.write((json.dumps(out) + "\\n").encode())
    if job["op"] == "end":
        break
"""


@pytest.fixture
def folder():
    """Shorter than ``tmp_path``: the path of a Unix socket is limited to 107 bytes."""
    with tempfile.TemporaryDirectory() as path:
        yield Path(path)


def config(folder, gpus):
    (folder / "scripts").mkdir()
    (folder / "stub.py").write_text(STUB)
    (folder / "scripts" / "worker.sh").write_text(f'exec "{sys.executable}" "{folder}/stub.py" "$@"\n')
    return {
        "workers": {"judge": [{"gpu": g, "fraction": 0.4} for g in gpus]},
        "gpus": [4, 5],
        "paths": {"tmp": str(folder)},
        "repo": str(folder),
        "inference": {"max_model_len": 4096, "max_num_seqs": 8, "chunk": 2},
    }


def test_rows_are_split_over_the_replicas_and_come_back_in_order(folder):
    workers = Workers(config(folder, [4, 5]), folder / "run")
    try:
        out = workers.generate("judge", "/m/judge", [{"messages": str(i), "seed": 0} for i in range(7)], {})
        assert [r["text"] for r in out] == [str(i) for i in range(7)]
        assert [r["gpu"] for r in out] == ["4", "5", "4", "5", "4", "5", "4"]
    finally:
        workers.stop_all()
    assert workers.info("judge", 0) is None and workers.info("judge", 1) is None


def test_a_gpu_outside_the_allowed_set_is_refused(folder):
    with pytest.raises(ValueError):
        Workers(config(folder, [3]), folder / "run")
