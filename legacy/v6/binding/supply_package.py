"""Anonymous, response-free replay of the complete-set sampling diagnostic."""

import argparse
import gzip
import hashlib
import inspect
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import supply_display as typeset
from . import supply_order as order
from . import supply_run as r
from .assessment import identity
from .freeze import commit, hashof, load

HERE = r.ROOT / "order"
PRIOR = HERE / "register.json"
RESULT = HERE / "audit.json"


def design():
    return dict(
        parent=r.verify(),
        scores=hashof(typeset.load()),
        code={p.name: identity(p) for p in (Path(__file__), Path(order.__file__))},
        goal="Check the archived draw index order in the three disjoint offline blocks at B=32. "
        "Use their own grade counts. Dispatch one reply at a time to each remaining prompt, "
        "in both forward and reverse order. Compare to all permutations with the same counts. "
        "For duplicate recall streams combine by draw index before removing repeated seeds.",
        test="Absolute differences between observed and expected number completed. "
        "Poisson binomial conditional law, Holm adjustment for all 36 settings.",
        history="Secondary check defined after computing the pooled completion curves. "
        "Observed order within each block has not yet been scored for this comparison.",
    )


def register():
    assert not RESULT.exists()
    commit(PRIOR, design())
    print("registered", hashof(load(PRIOR)))


def validate():
    stamp = hashof(design())
    assert hashof(load(PRIOR)) == stamp
    return stamp


def ledger():
    rows = r.cases("train")
    blocked = {int(k) for k in r.collisions()}
    led = {}
    for b in r.MODELS:
        for mode in r.BLOCKS:
            bank = load(r.ROOT / f"inputs-{b}-{mode}.json")["data"]
            for t in r.FILE_TRIALS:
                col = defaultdict(list)
                with r.source(b, mode, t).open() as stream:
                    for line in stream:
                        obs = json.loads(line)
                        i = obs["idx"]
                        assert len(col[i]) == obs["k"]
                        key = r.seed("samples", "train", t, i, len(col[i]))
                        assert key == obs["seed"]
                        val = int(obs["finish"] == "stop" and r.quality(rows[i], obs["text"], mode))
                        col[i].append("." if t >= 100 and key in blocked else str(val))
                ordered = ["".join(col[i]) for i in range(len(rows))]
                assert len(ordered) == len(col) == 1024
                assert all(len(a) == (32 if t >= 100 else 8) for a in ordered)
                led[f"{b}/{mode}/{t}"] = ordered
            assert restore(led, b, mode) == bank
    return led


def restore(led, b, mode):
    def scores(time):
        values = [led[f"{b}/{mode}/{t}"] for t in time]
        rows = ["".join(x).replace(".", "") for x in zip(*values, strict=True)]
        assert all(set(z) <= set("01") for z in rows)
        return [[z.count("1"), len(z)] for z in rows]

    return dict(size=b, mode=mode, survey=[scores([t]) for t in (27, 37, 47)], pool=scores((127, 137, 147)), drop=5)


def check():
    stamp = validate()
    order.toy()
    led = ledger()
    commit(HERE / "grades.json", led)
    results = order.replay(led)
    for key, val in results.items():
        print(key, val["count"], round(val["expected"], 3), round(val["tail"], 6), round(val["holm"], 6))
    doc = dict(design=stamp, grades=hashof(led), results=results)
    commit(RESULT, doc)
    print("checked", hashof(doc))


def driver(parent, stamp, draws):
    base = inspect.getsource(r)
    base = base[base.index("CONDITIONS =") : base.index("def source(")]
    code = (
        """from math import log
from pathlib import Path
import gzip, hashlib, json
import numpy as np
import supply as alg
import supply_order as order

ROOT=Path(".")
stored={}
TRIALS=(27,37,47)
def hashof(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()

def load(file):
    return stored[file.name]

def commit(file,obj):
    assert file.name not in stored
    stored[file.name]=obj

"""
        + base
    )
    code += "\ndef verify():return " + repr(parent) + "\n"
    for func in (restore, r.score, r.divergence, r.limits, r.bootstrap, r.report):
        code += "\n" + inspect.getsource(func)
    code += f"""
if __name__=="__main__":
    assert __debug__
    led=json.loads(gzip.decompress(Path("grades.json.gz").read_bytes()))
    assert hashof(led)=={draws["grades"]!r}
    for b in MODELS:
        for mode in BLOCKS:
            table=restore(led,b,mode)
            commit(Path(f"inputs-{{b}}-{{mode}}.json"),dict(design=verify(),data=table))
        for cond in CONDITIONS:
            mode="base" if cond=="direct" else "recall"
            rec=load(Path(f"inputs-{{b}}-{{mode}}.json"))
            for event in alg.EVENTS:
                data=score(b,cond,event,rec["data"])
                commit(Path(f"series-{{b}}-{{cond}}-{{event}}.json"),dict(design=verify(),data=data))
    report()
    observed=stored["complete.json"]
    # Compare source arrays by hash on the reference software and the
    # derived table with tolerance for reduction order in linear algebra.
    expected=json.loads(Path("reference.json").read_bytes())
    assert observed["design"]==expected["design"]
    same=sum(observed["table"][k]["hash"]==row["hash"] for k,row in expected["table"].items())
    print("Exact episode-level table hashes",same,len(observed["table"]))
    for k,info in expected["table"].items():
        result=observed["table"][k]
        assert info["attainable"]==result["attainable"]
        for key,row in info["average"].items():
            np.testing.assert_allclose(row,result["average"][key],atol=1.e-10,rtol=0)
        np.testing.assert_allclose(info["limits"],result["limits"],atol=1.e-10,rtol=0)
    assert set(expected["tests"]["values"])==set(observed["tests"]["values"])
    for k,x in observed["tests"]["values"].items():
        ref=expected["tests"]["values"][k]
        np.testing.assert_allclose([ref["point"],*ref["interval"]],[x["point"],*x["interval"]],atol=1.e-8,rtol=0.)
    assert hashof(expected)=={stamp!r}
    order.toy()
    check=order.replay(led)
    actual=json.loads(Path("index-order.json").read_bytes())
    assert hashof(actual)=={hashof(draws["results"])!r}
    for k,x in check.items():
        for name in x:
            assert abs(x[name]-actual[k][name])<1.e-9
    print("Verified probabilities, confidence limits and index-order checks")
"""
    compile(code, "replay.py", "exec")
    return code


def package():
    registration = validate()
    doc = load(RESULT)
    assert doc["design"] == registration
    results = typeset.load()
    grade_path = HERE / "grades.json"
    assert hashof(load(grade_path)) == doc["grades"]
    module = Path(r.__file__).parent
    manifest = """# Collecting complete sets

Run from the unpacked folder with Python 3.11 and NumPy 2.3.5. No model
or other packages are needed. Run python test_supply.py and then
python replay.py. Keep assertions enabled.

grades.json.gz contains binary grades in the original order by episode,
prompt and draw. A dot removes a draw whose random seed overlaps another.
The four prompt positions are contiguous. Direct and masked prompts are
named base and recall. Entries 27, 37 and 47 are surveys. Entries 127,
137 and 147 are separate offline pools of nominally 32 replies per prompt.
Only grades are included. This replay cannot regenerate model answers.

Reference values are probabilities. The first dimension in every curve
indexes the cost (8, 16, 32, 64 or 96 replies per episode). The reported
uncertainty is conditional on the frozen model and the study design.
The sequential calculation assumes prompt feedback after each reply.
index-order.json checks the separate 32-draw pools in stored draw order.
The flag 'hit' demands a positive in each stream. 'mixed' demands both grades.
The merged setting has two streams, one per distinct masked request.
"""
    sources = {
        "grades.json.gz": gzip.compress(grade_path.read_bytes(), mtime=0),
        "replay.py": driver(r.verify(), hashof(results), doc).encode(),
        "reference.json": (r.ROOT / "complete.json").read_bytes(),
        "index-order.json": json.dumps(doc["results"], sort_keys=True).encode(),
        "README.md": manifest.encode(),
    }
    for filename in ("supply.py", "supply_order.py", "test_supply.py"):
        sources[filename] = (
            (module / filename).read_bytes().replace(b"from . import supply as s", b"import supply as s")
        )
    sources["SHA256SUMS"] = "".join(
        hashlib.sha256(v).hexdigest() + "  " + k + "\n" for k, v in sorted(sources.items())
    ).encode()
    with TemporaryDirectory(dir=HERE) as w:
        root = Path(w)
        temp = root / "sampling.zip"
        with ZipFile(temp, "w") as z:
            for k, val in sorted(sources.items()):
                if k.endswith(".py"):
                    assert not any(word in val for word in (b"/raid/", b"/home/", b"from binding", b"import binding"))
                f = ZipInfo(k, (2025, 1, 1, 0, 0, 0))
                f.external_attr = 0o100644 << 16
                z.writestr(f, val, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(temp) as z:
            assert set(z.namelist()) == set(sources)
            for k, val in sources.items():
                assert z.read(k) == val
                (root / k).write_bytes(z.read(k))
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="2")
        for script in ("test_supply.py", "replay.py"):
            proc = subprocess.run([sys.executable, script], env=env, cwd=root, text=True, capture_output=True)
            if proc.returncode:
                raise RuntimeError(proc.stderr[-900:])
            print(proc.stdout.splitlines()[-1])
            if script == "replay.py":
                assert "Exact episode-level table hashes 12 12" in proc.stdout
        dest = HERE / f"collection-{identity(temp)}.zip"
        if not dest.exists():
            os.link(temp, dest)
        assert identity(temp) == identity(dest)
        print(dest.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "package", "register", "verify"))
    arg = parser.parse_args()
    {"check": check, "package": package, "register": register, "verify": validate}[arg.action]()
