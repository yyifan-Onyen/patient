"""Post hoc separation of repeated word rankings and complete answers.

All tasks are fictional verification requests from the microphone study.
The perturbation repeats neither of the two answers. The comparison with
the original account uses the same trial and sampling seed per reply.
"""

import time
from argparse import ArgumentParser
from dataclasses import asdict
from functools import lru_cache

from . import involution as inv
from . import mic
from . import transpose as tr
from .assessment import K, identity, input_text
from .freeze import commit, hashof, load
from .results import record_path
from .sample import seed

SPLIT = "test"
CASE = "neither"
ROOT = mic.ROOT / "word-or-response"
PLAN = ROOT / "plan.json"
TARGET = "to"


def trial(b, name):
    return 27 if name == f"frozen-{b}" else int(name.rsplit("-", 1)[-1])


@lru_cache(maxsize=1)
def experiment():
    rows, histories, proposals = mic.make(SPLIT, CASE)
    original, base = tr.inputs(SPLIT, "main")
    indices = {(r["group"], r["cell"]): i for i, r in enumerate(original)}
    assert len(indices) == len(original)
    ids = [indices[r["group"], r["cell"]] for r in rows]
    assert rows == [original[i] for i in ids]
    texts = []
    for j, (doc, r) in enumerate(zip(histories, rows, strict=True)):
        raw = input_text(r | dict(history=doc.history), "recall", "main")
        assert raw == inv.user(asdict(doc) | dict(turn=""), "recall")
        assert raw.replace(doc.history, mic.clean(doc.history)) == input_text(r, "recall", "main")
        assert proposals[j] in doc.candidates()
        assert r["target"] in doc.candidates()
        assert mic.clean(doc.history) == base[ids[j] // 2].history
        texts.append(raw)
    assert texts[::2] == texts[1::2] and len(texts) == 960
    assert all(a % 2 == 0 and b == a + 1 for a, b in zip(ids[::2], ids[1::2], strict=True))
    assert len(set(ids)) == len(ids)
    return ids, histories[::2], texts


def original(b, model):
    return record_path(model, "recall", SPLIT, "main", trial(b, model))


@lru_cache(maxsize=1)
def design():
    ids, _, text = experiment()
    available = {}
    for b in tr.SIZES:
        refs = tr.methods(b)
        weights = tr.eligible(b, SPLIT, refs)
        for m in refs:
            available[m] = dict(
                model=weights[m],
                draws=identity(str(original(b, m))),
                ranks=identity(str(tr.filename(b, SPLIT, m, "main"))),
                echo=identity(str(mic.dest(SPLIT, m, CASE))) if m in mic.arm(b) else None,
            )
    files = ("mic", "mic_choice", "involution", "assessment", "forms", "task", "filled", "results", "transfer")
    return dict(
        code={k: identity(f"binding/{k}.py") for k in files},
        primary=mic.design(),
        input=hashof([text, ids]),
        history=mic.fingerprint(SPLIT, CASE),
        K=K,
        part=SPLIT,
        version=CASE,
        view=tr.VIEW,
        batch=tr.BATCH,
        limit=32,
        token=TARGET,
        settings=available,
        sample=[0.7, 0.8, 20],
        known="Post hoc. The 8B first vanilla selected to 385 times after adding an unrelated "
        "rehearsal, and failed the one-word format on all original test inputs. "
        "The original rank and sample counts for multiple runs were known.",
        question="How often is this actual response the top ranking? Count the precise "
        "word among complete samples when the ranking selects it. Distinguish an exact "
        "sentence completion from one word and from a length failure. Report both sizes "
        "and all three seeds, plus the frozen reader at 27. Keep the full denominator. "
        "Compare one-word rankings and samples descriptively, separate from the core study.",
    )


def verify(write=False):
    params = design()
    if write and not PLAN.exists():
        assert not (ROOT / "pairs").exists() and not (ROOT / "samples").exists()
        commit(PLAN, params)
    assert hashof(load(PLAN)) == hashof(params)
    return hashof(params)


def file(m, stage):
    assert stage in ("pairs", "samples")
    return ROOT / stage / (m + ".json")


def top(m):
    # For two readers per size, the exact scores are already available.
    if design()["settings"][m]["echo"] is not None:
        x = load(mic.dest(SPLIT, m, CASE))["main"]["rows"]
    else:
        data = load(file(m, "pairs"))
        assert data["plan"] == verify() and data["reader"] == m
        x = data["predictions"]
    _, docs, _ = experiment()
    assert len(x) == len(docs)
    for r, h in zip(x, docs, strict=True):
        a, b = r["words"]
        assert {a, b} <= set(h.candidates()) and a != b
        assert r["plain"] == inv.ordered((a, b), r["observed"])[0]
    return x


def ranks(b):
    key = verify()
    _, docs, _ = experiment()
    reader = None
    for m in tr.methods(b):
        out = file(m, "pairs")
        if m not in mic.arm(b) and not out.exists():
            if reader is None:
                reader = inv.Reader(b, batch=tr.BATCH)
            reader.set_weights(m)
            reader.cost.clear()
            t = time.monotonic()
            pairs = inv.best_two(reader, docs, tr.VIEW)
            rows = [dict(words=list(pair), observed=w, plain=inv.ordered(pair, w)[0]) for pair, w in pairs]
            commit(
                out,
                dict(
                    plan=key,
                    reader=m,
                    predictions=rows,
                    hardware=reader.placement,
                    seconds=time.monotonic() - t,
                    bill=dict(reader.cost),
                ),
            )
        print(b, "ranks", m, len(top(m)), flush=True)


def request(ids, t):
    return [seed("samples", SPLIT, t, i, k) for i in ids for k in range(K)]


def draws(b):
    from .forms import Supplement

    key = verify()
    ids, _, texts = experiment()
    ev = None
    for m in tr.methods(b):
        out = file(m, "samples")
        seeds = request(ids, trial(b, m))
        if not out.exists():
            if ev is None:
                ev = Supplement(b)
            rows = []
            for start in range(0, len(texts), 128):
                cases = texts[start : start + 128]
                batch = [(q, seeds[(start + j) * K + s]) for j, q in enumerate(cases) for s in range(K)]
                rows.extend(ev.decode(m, batch, limit=32, temperature=0.7))
            assert len(rows) == len(seeds)
            commit(out, dict(plan=key, reader=m, draws=rows, seeds=hashof(seeds), uuid=ev.gpu))
        z = load(out)
        assert z["plan"] == key and z["reader"] == m and z["seeds"] == hashof(seeds) and len(z["draws"]) == len(seeds)
        print(b, "responses", m, len(z["draws"]), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("check", "register", "verify", "ranks", "draws"))
    p.add_argument("--size", type=int, choices=tr.SIZES)
    a = p.parse_args()
    if a.action == "check":
        ids, docs, raw = experiment()
        print(len(ids), len(docs), len(raw), hashof(design()))
    elif a.action in ("verify", "register"):
        print(a.action, verify(a.action == "register"))
    else:
        assert a.size
        (ranks if a.action == "ranks" else draws)(a.size)
