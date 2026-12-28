"""Exercise an internally generated reconstruction archive from a clean directory."""

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

SHIM = r"""
import os,runpy,sys
base,engine=(os.path.realpath(x)+"/"for x in (os.getcwd(),sys.prefix))
if not engine.startswith(base.split("/runs/")[0]+"/envs/"):
    raise ValueError("Use the project interpreter")
def allow(event,args):
    if event.startswith("socket.") or event in {"subprocess.Popen","os.system"}:
        raise RuntimeError("Unexpected service or subprocess in offline replay")
    if event!="open" or not isinstance(args[0],(str,bytes)):return
    target=os.path.realpath(os.fsdecode(args[0]))
    if target.startswith(("/raid/","/home/")) and not target.startswith((base,engine)):
        raise RuntimeError("File outside replay directory or environment")
sys.addaudithook(allow)
sys.argv=["replay.py"]+sys.argv[1:]
runpy.run_path("replay.py",run_name="__main__")
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_checks(folder):
    seen = {}
    for entry in (folder / "SHA256SUMS").read_text().splitlines():
        value, p = entry.split("  ", 1)
        file = folder / p
        assert p not in seen and folder in file.resolve().parents
        assert not file.is_symlink() and file.is_file()
        seen[p] = value
        assert value == digest(file.read_bytes())
    members = {str(z.relative_to(folder)) for z in folder.rglob("*") if z.is_file()}
    assert members == set(seen) | {"SHA256SUMS"}
    return members


def run(part, stamp):
    assert __debug__ and re.fullmatch("[a-f0-9]{64}", stamp)
    root = Path(os.environ["OUT"]).resolve()
    assert str(root) == os.environ["OUT"] and root.is_relative_to(Path(os.environ["R"]) / "runs")
    home = root / "replication" / part / stamp
    (z,) = home.glob("*-analysis.zip")
    assert stamp == digest(z.read_bytes())
    name = z.name.removesuffix("-analysis.zip")
    option = {"LastQuestion": "--refit", "Verification": "--trajectories"}[name]
    with tempfile.TemporaryDirectory(prefix="independent-", dir=home) as work:
        with zipfile.ZipFile(z) as bundle:
            assert bundle.testzip() is None
            names = bundle.namelist()
            assert len(names) == len(set(names))
            for file in names:
                assert file.startswith(name + "/") and re.fullmatch("[A-Za-z0-9_.\\-/]+", file)
                assert ".." not in file and not file.endswith("/")
                assert bundle.getinfo(file).external_attr >> 16 == 0o100644
            bundle.extractall(work)
        folder = Path(work) / name
        members = read_checks(folder)
        assert len(members) == len(names)
        env = {k: os.environ[k] for k in ("CUDA_HOME", "LD_PRELOAD", "PATH")}
        env.update(
            HOME=work,
            TMPDIR=work,
            LC_ALL="C.UTF-8",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
        )

        def exercise():
            return subprocess.run(
                [sys.executable, "-I", "-B", "-c", SHIM, option],
                cwd=folder,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=2400,
            )

        original = exercise()
        if original.returncode or b"Offline reconstruction passed." not in original.stdout:
            raise RuntimeError(original.stdout.decode(errors="replace")[-1100:])
        assert read_checks(folder) == members
        internal = folder / "data/scope.json.gz"
        payload = internal.read_bytes()
        scope = json.loads(gzip.decompress(payload))
        assert scope["split"] == part
        # Change only a copy in the temporary extraction. The archive never changes.
        internal.write_bytes(gzip.compress(json.dumps(scope | dict(split="invalid")).encode()))
        rejection = exercise()
        assert rejection.returncode != 0 and b"AssertionError: data/scope.json.gz" in rejection.stdout
        assert b"Offline reconstruction passed." not in rejection.stdout
    assert stamp == digest(z.read_bytes())
    proof = dict(
        package=stamp,
        split=part,
        members=len(members),
        flag=option,
        script=digest(Path(__file__).read_bytes()),
        interpreter=sys.version.split()[0],
        clean=True,
        integrity_rejection=True,
        empty_env_project_keys=True,
        threads=1,
    )
    report = home / ("offline-" + proof["script"][:12] + ".json")
    content = json.dumps(proof, indent=2, sort_keys=True) + "\n"
    if not report.exists():
        report.write_text(content)
    assert report.read_text() == content
    print(name, part, len(members), "detached replay passed, altered scope rejected", stamp)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    p.add_argument("sha256")
    a = p.parse_args()
    run(a.part, a.sha256)
