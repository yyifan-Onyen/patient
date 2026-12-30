"""Closed-form check of parameter drift in already saved checkpoints.

No parameters are written or updated. In particular we never execute a
trainer, step an optimizer, or evaluate the training objective. All tensors
are loaded from the local trainer's own checkpoints on CPU.
"""

import argparse
import math
import time
from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch
from safetensors.torch import load_file

from . import no_signal as recipe
from .assessment import identity
from .freeze import commit, load
from .sample import model, seed

ROOT = recipe.STUDY / "measure"
B1 = 0.9
B2 = 0.999
EPS = 1.0e-8
LR = 1.0e-4
D = recipe.STRIDE


@lru_cache(2)
def keys(b):
    """Obtain module order without allocating any weights."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model(b), local_files_only=True)
    with torch.device("meta"):
        shell = AutoModelForCausalLM.from_config(cfg)
    ordered = []
    for name, module in shell.named_modules():
        if not name.startswith("model.layers.") or not isinstance(module, torch.nn.Linear):
            continue
        for factor in ("A", "B"):
            ordered.append(f"base_model.model.{name}.lora_{factor}.weight")
    assert len(ordered) == len(set(ordered)) == recipe.TENSORS
    return tuple(ordered)


def snapshot(name, t, names):
    folder = recipe.checkpoint(name, t)
    config = load(folder / "adapter_config.json")
    assert config["lora_alpha"] == 32 and config["r"] == 16 and not config.get("use_dora")
    assert not config.get("use_rslora")
    raw = load_file(folder / "adapter_model.safetensors", device="cpu")
    assert set(raw) == set(names)
    stored = torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=True, mmap=True)
    groups = [z for z in stored["param_groups"] if z["params"]]
    assert len(groups) == 1
    group = groups[0]
    assert group["params"] == list(range(len(names)))
    assert group["weight_decay"] == 0 and group["fused"] and not group["amsgrad"]
    assert not group["maximize"] and group["betas"] == (B1, B2)
    assert group["eps"] == EPS and group["lr"] == LR
    answer = []
    for ix, k in enumerate(names):
        w = raw[k]
        state = stored["state"][ix]
        assert state["step"].item() == t
        m, v = state["exp_avg"], state["exp_avg_sq"]
        assert w.shape == m.shape == v.shape and w.ndim == 2
        assert w.dtype == m.dtype == v.dtype == torch.float32
        answer.append((w, m, v))
    return answer


def verify_duplicate(name, names):
    short = name.replace("-vanilla-", "-uniform-")
    assert short != name
    for t in recipe.stops(short):
        left = recipe.checkpoint(name, t) / "adapter_model.safetensors"
        right = recipe.checkpoint(short, t) / "adapter_model.safetensors"
        if identity(left) == identity(right):
            continue
        a, b = load_file(left, device="cpu"), load_file(right, device="cpu")
        assert set(names) == set(a) == set(b)
        assert all(torch.equal(a[k], b[k]) for k in names)


def squared(v):
    return float(torch.sum(v * v, dtype=torch.float64))


def matrix_size(b, a):
    """Squared Frobenius norm of BA via rank-sized Gram matrices."""
    assert b.dtype == a.dtype == torch.float64
    return float(((b.T @ b) * (a @ a.T)).sum())


def effective(before, after):
    # Compute B_new A_new - B_old A_old with small differences taken first.
    # Using float64 and this identity avoids cancellation of two large norms.
    keys = defaultdict(float)
    changed = 0
    for j in range(0, len(before), 2):
        a, b = (before[i][0].double() for i in (j, j + 1))
        c, d = (after[i][0].double() for i in (j, j + 1))
        left = torch.cat([d - b, b], dim=1)
        right = torch.cat([c, c - a], dim=0)
        delta = matrix_size(left, right)
        assert delta >= 0
        changed += int(delta > 0)
        # alpha/r = 2 for the frozen study. Use the actual scaled update.
        keys["start"] += 4 * matrix_size(b, a)
        keys["end"] += 4 * matrix_size(d, c)
        keys["change"] += 4 * delta
    return dict(
        **{k: math.sqrt(v) for k, v in keys.items()},
        changed=changed,
        relative=math.sqrt(keys["change"] / keys["start"]),
    )


def forecast(step, m, v):
    """Sum the geometric continuation in real arithmetic, bias corrections included."""
    assert m.dtype == v.dtype == np.float64 and v.shape == m.shape and np.all(v >= 0)
    j = np.arange(1, D + 1, dtype=float)
    adjusted = np.sqrt(1 - B2 ** (step + j))
    coef = -LR * B1**j * adjusted / (1 - B1 ** (step + j))
    denominator = np.sqrt(v[..., None]) * B2 ** (0.5 * j) + EPS * adjusted
    return m * (coef / denominator).sum(-1)


def check_algebra():
    g = torch.Generator().manual_seed(3451)
    for n in (1, 7, 16):
        b, d = [torch.randn(31, n, dtype=torch.float64, generator=g) for _ in range(2)]
        a, c = [torch.randn(n, 43, dtype=torch.float64, generator=g) for _ in range(2)]
        assert np.isclose(matrix_size(b, a), squared(b @ a))
        left, right = torch.cat((d - b, b), 1), torch.cat((c, c - a), 0)
        assert np.isclose(matrix_size(left, right), squared(d @ c - b @ a))
    for t in (32, 64, 96):
        m = np.asarray([0.0, 1.0, -1.0, 1.0e-9])
        v = np.asarray([0.0, 1.0, 1.0, 1.0e-16])
        ans = forecast(t, m, v)
        check = np.array(
            [
                math.fsum(
                    -LR * mu * (B1**j) / (1 - B1 ** (t + j)) / (math.sqrt(val * (B2**j) / (1 - B2 ** (t + j))) + EPS)
                    for j in range(1, D + 1)
                )
                for mu, val in zip(m, v, strict=True)
            ]
        )
        np.testing.assert_allclose(ans, check, rtol=1.0e-12, atol=1.0e-22)
    for b in recipe.MODELS:
        q = keys(b)
        assert q[0].endswith("0.self_attn.q_proj.lora_A.weight")
        assert all(k.rsplit("_", 1)[-1].startswith("AB"[i % 2]) for i, k in enumerate(q))
    print("Module, low-rank and displacement identities checked.")


def compare(name, before, after, t):
    measurements = defaultdict(float)
    unchanged = 0
    n = 0
    for start, stop in zip(before, after, strict=True):
        x, m, v = start
        y, m_next, v_next = stop
        n += x.numel()
        # Only reductions and reads. All snapshots remain immutable.
        drift = y - x
        measurements["movement"] += squared(drift)
        measurements["start"] += squared(x)
        measurements["change_m"] += squared(m_next - (B1**D) * m)
        measurements["change_v"] += squared(v_next - (B2**D) * v)
        measurements["end_m"] += squared(m_next)
        measurements["end_v"] += squared(v_next)
        unchanged += int((x == y).sum())
    take = []
    for idx, (start, stop) in enumerate(zip(before, after, strict=True)):
        x, m, v = start
        y = stop[0]
        # Uniform draws within every tensor, without replacement.
        rng = np.random.default_rng(seed("zero", name, t, idx))
        where = rng.choice(x.numel(), size=recipe.SAMPLE, replace=False)
        fields = [z.numpy().reshape(-1)[where].astype(float) for z in (x, y, m, v)]
        take.append(np.stack(fields))
    assert len(take) == recipe.TENSORS
    x, y, m, v = np.concatenate(take, axis=1)
    delta = y - x
    predicted = forecast(t, m, v)
    residual = delta - predicted
    # Per-coordinate scale for an absolute check in addition to the norm.
    unit = np.finfo(np.float32).eps * np.maximum(abs(x), abs(y))
    tolerance = 2 * D * unit + 5.0e-5 * abs(predicted)
    movement = float(np.linalg.norm(delta))
    dev = float(np.linalg.norm(residual))
    ref = float(np.linalg.norm(predicted))
    cosine = float(delta @ predicted / movement / ref) if movement * ref > 0 else None
    result = dict(
        n=n,
        moved=n - unchanged,
        adapter=math.sqrt(measurements["movement"]),
        relative=math.sqrt(measurements["movement"] / measurements["start"]),
        first=math.sqrt(measurements["change_m"] / measurements["end_m"]),
        second=math.sqrt(measurements["change_v"] / measurements["end_v"]),
        scaled=effective(before, after),
        checked=len(delta),
        above=int((abs(residual) > tolerance).sum()),
        max_abs=float(np.max(abs(residual))),
        drift=movement,
        residual=dev,
        expected=ref,
        cosine=cosine,
        relative_error=dev / movement if movement > 0 else None,
        predicted_effect=ref / (ref + movement) if ref + movement > 0 else None,
    )
    assert result["checked"] == recipe.SAMPLE * recipe.TENSORS
    return result


def inspect(name):
    names = keys(int(name.split("-")[1]))
    trace = recipe.observed(name)
    if "-vanilla-" in name:
        verify_duplicate(name, names)
    rows = []
    start = snapshot(name, D, names)
    for i, j in recipe.intervals(name):
        end = snapshot(name, j, names)
        obs = trace[i:j]
        rec = {k: sum(x[k] for x in obs) for k in obs[0]}
        assert (rec["active"] == 0) == (rec["mixed"] == 0)
        stats = compare(name, start, end, i)
        line = dict(run=name, begin=i, end=j, training=rec, **stats)
        rows.append(line)
        print(
            name,
            i,
            rec["active"],
            stats["moved"],
            stats["above"],
            *(
                round(x, 9) if x is not None else None
                for x in (stats["first"], stats["second"], stats["scaled"]["relative"], stats["cosine"])
            ),
            flush=True,
        )
        start = end
    return rows


def path(name):
    return ROOT / (name + ".json")


def run():
    check_algebra()
    plan = recipe.verify()
    here = identity(__file__)
    t = time.monotonic()
    for name in recipe.runs():
        if not path(name).is_file():
            rows = inspect(name)
            commit(path(name), dict(plan=plan, script=here, rows=rows))
        item = load(path(name))
        assert item["script"] == here and item["plan"] == plan
        print("Checked", name, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("check", "measure", "trial"))
    p.add_argument("--name", choices=recipe.runs())
    a = p.parse_args()
    if a.action == "check":
        check_algebra()
    elif a.action == "measure":
        run()
    else:
        assert a.name
        check_algebra()
        print(inspect(a.name)[0])
