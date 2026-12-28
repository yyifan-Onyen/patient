"""Precommit an offline audit of frozen LoRA checkpoints and zero-reward variation.

Observational, after inspecting training curves. No optimizer is executed.
All reads concern the original direct-response jobs. We report the overlapping
uniform/vanilla prefix once after verifying its identity.
"""

import itertools
from argparse import ArgumentParser
from functools import lru_cache

from .assessment import identity
from .curriculum import quality
from .freeze import commit, hashof, load
from .learn import SAVE
from .sample import OUT
from .task import cases, standard

STUDY = OUT / "no-signal"
PLAN = STUDY / "design.json"
MODELS = (4, 8)
TREATMENTS = ("paired", "shuffle", "vanilla")
TRIALS = (27, 37, 47)
STRIDE = 32
TENSORS = 504
SAMPLE = 1024


def runs():
    return [f"base-{b}-{arm}-{t}" for b, arm, t in itertools.product(MODELS, TREATMENTS, TRIALS)]


def checkpoint(name, step):
    return SAVE / name / f"checkpoint-{step}"


def stops(name):
    return (32, 64, 96, 128) if "-vanilla-" in name else (32, 64, 96)


def intervals(name):
    return zip(stops(name)[:-1], stops(name)[1:], strict=True)


def ledger(name):
    data = load(OUT / name / "done.json")
    h = [rec for rec in data["history"] if "grad_norm" in rec]
    assert len(h) == data["steps"] == max(stops(name))
    assert [z["step"] for z in h] == list(range(1, len(h) + 1))
    return h


@lru_cache(maxsize=1)
def design():
    allnames = runs()
    stamps = {m: {} for m in allnames}
    blocks = {}
    duplicate = {}
    for m, checks in stamps.items():
        h = ledger(m)
        for k in stops(m):
            folder = checkpoint(m, k)
            checks[str(k)] = {
                f: identity(folder / f)
                for f in ("optimizer.pt", "adapter_model.safetensors", "adapter_config.json", "trainer_state.json")
            }
        draw_digests = [identity(OUT / m / f"draw-{j:03d}.json") for j in range(len(h))]
        blocks[m] = dict(done=identity(OUT / m / "done.json"), draws=hashof(draw_digests))
        if "-vanilla-" in m:
            alias = m.replace("-vanilla-", "-uniform-")
            q = ledger(alias)
            assert all(
                u[k] == v[k]
                for u, v in zip(h[:96], q, strict=True)
                for k in ("grad_norm", "frac_reward_zero_std", "reward", "learning_rate")
            )
            duplicate[alias] = []
            for k in stops(alias):
                params = identity(checkpoint(alias, k) / "adapter_model.safetensors")
                duplicate[alias].append(params)
    return dict(
        files={
            f: identity("binding/" + f + ".py")
            for f in ("no_signal", "learn", "task", "curriculum", "sample", "assessment")
        },
        stops=stamps,
        uniform=duplicate,
        online=blocks,
        known="Post hoc after seeing the dev and training outcomes, some test outcomes and a preliminary "
        "count of zero-norm log segments. We checked the 4B seed 27 paired optimizer shapes, "
        "parameter types, hyperparameters and step. We had not computed weight displacements.",
        include="Each successive pair of saved steps. Remove the common uniform prefix only on "
        "confirmation that every parameter at each of the three step numbers is identical.",
        question="When no group in a 32-step block has heterogeneous rewards and every logged norm is zero, "
        "do weights really stop moving? What displacement follows from the earlier first and second moments? "
        "Do the effective low-rank module matrices change, and does the dominant training answer change?",
        negative="Also compare each segment with at least one new nonzero gradient against the no-gradient forecast.",
        analyses="No new training, no new test data, no significance tests. Run and block are the units, "
        "no confidence interval across tensor entries. Measure all parameter entries and effective modules. "
        "Compare the no-gradient prediction with a uniform deterministic sample within each tensor.",
        sample=SAMPLE,
        tensors=TENSORS,
        stride=STRIDE,
        formula="d(t,j) = -lr * b1^j m_t sqrt(1-b2^(t+j)) / "
        "[(1-b1^(t+j)) (sqrt(b2^j v_t) + eps sqrt(1-b2^(t+j)))] for j=1..32. "
        "Compare sum of these displacements with the observed parameter difference.",
    )


def verify(create=False):
    x = design()
    if create and not PLAN.exists():
        assert not (STUDY / "measure").exists()
        commit(PLAN, x)
    assert hashof(load(PLAN)) == hashof(x)
    return hashof(x)


def observed(name):
    rows = cases("train")
    raw = ledger(name)
    traces = []
    for i, d in enumerate(raw):
        seq = load(OUT / name / f"draw-{i:03d}.json")["samples"]
        assert len(seq) == 256
        mixed = 0
        yes = 0
        earned = 0
        for j in range(0, 256, 8):
            sub = seq[j : j + 8]
            assert len(set(y[0] for y in sub)) == 1
            bit = []
            for ix, s, stop, p, *_ in sub:
                assert p in (0, 1) and p == int(stop == "stop" and quality(rows[ix], s, "base"))
                earned += int(p)
                bit.append(p)
                yes += int(stop == "stop" and standard(s) == "yes")
            mixed += int(len(set(bit)) > 1)
        assert abs(d["reward"] - earned / 256) < 1.0e-6
        assert abs(d["frac_reward_zero_std"] - (1 - mixed / 32)) < 1.0e-6
        if i >= STRIDE:
            assert d["learning_rate"] == 0.0001
        traces.append(dict(mixed=mixed, active=int(d["grad_norm"] > 0), yes=yes, hits=earned))
    return traces


def check():
    summary = []
    for m in runs():
        h = observed(m)
        for a, b in intervals(m):
            z = h[a:b]
            mixed = sum(item["mixed"] for item in z)
            active = sum(item["active"] for item in z)
            assert (active == 0) == (mixed == 0)
            summary.append((m, a, b, mixed, active))
    print(len(summary), sum(v[-1] == 0 for v in summary), hashof(summary))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("mode", choices=("ledger", "register", "verify"))
    a = p.parse_args()
    if a.mode == "ledger":
        check()
    else:
        print(verify(a.mode == "register"))
