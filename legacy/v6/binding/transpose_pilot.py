"""Costed train-only pilot of answer interchange."""

import sys

from .assessment import identity
from .freeze import commit
from .involution import ROOT, VIEWS, Reader, best_two, grade, read, visible
from .task import cases


def experiment(b):
    import torch

    rows = cases("pilot")
    docs = [visible(r, "main") for r in rows[::2]]
    ev = Reader(b, batch=32)
    for view in VIEWS:
        result = read(ev, docs, view)
        check = best_two(ev, docs[:3], view, all_words=True)
        cost = dict(ev.cost)
        for (p, s), r in zip(check, result["rows"][:3], strict=True):
            print("branch", p, s, r["words"], r["observed"], flush=True)
            assert p == r["words"] and max(abs(s[w] - r["observed"][w]) for w in p) < 1e-6
        scores = grade(rows, result["rows"])
        print(b, view, scores, result["actual"], result["alternate"], flush=True)
        commit(
            ROOT / f"pilot-{b}-{view}.json",
            result
            | dict(
                b=b,
                view=view,
                training_only=True,
                scores=scores,
                model=ev.label,
                placement=ev.placement,
                peak=torch.cuda.max_memory_allocated(),
                check=cost,
                code={a: identity("binding/" + a + ".py") for a in ("involution", "transpose_pilot")},
            ),
        )
    print("complete", b, torch.cuda.max_memory_allocated() / 2**30, flush=True)


if __name__ == "__main__":
    experiment(int(sys.argv[1]))
