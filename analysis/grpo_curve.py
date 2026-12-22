"""Reproduce the Table 2 policy's training reward curve from local logs, without model inference."""

from math import isclose
from pathlib import Path
from statistics import mean

from legacy.v5.patientrsi.baselines.grpo import plan
from ocd_bench import config
from ocd_bench.store import read_json


def rewards(root, schedule, through):
    """Index each batch by the policy that sampled it, before the batch's optimizer updates."""
    expected = schedule | {"items": len(schedule["items"])}
    if read_json(root / "grpo_plan.json") != expected:
        raise ValueError(f"Different training budget in {root}")
    per_batch = schedule["replies"] // schedule["generations"]
    curve = {}
    for i in range(schedule["generations"]):
        step = i * schedule["updates_per_generation"]
        if step > through:
            break
        batch = read_json(root / "grpo" / f"gen-{i:04d}" / "summary.json")
        if (batch["generation"], batch["pairs"], batch["replies"], batch.get("variant", "full")) != (
            i,
            per_batch // schedule["num_generations"],
            per_batch,
            "full",
        ):
            raise ValueError(f"Unexpected rollout in {root} at {step}")
        curve[step] = batch["mean_reward"]
    return curve


def windows(curve):
    # An update window 51–100 consumes batches sampled at steps 50, 55, ..., 95.
    complete_windows = len(curve) // 10
    return {end: mean(curve[s] for s in range(end - 50, end, 5)) for end in range(50, 50 * complete_windows + 1, 50)}


def draw(curve):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, teal, blue = "#16364a", "#00796f", "#6393bd"
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.subplots_adjust(left=0.09, right=0.967, top=0.80, bottom=0.18)
    fig.text(0.09, 0.91, "Ours   /   GRPO training reward", color=ink, fontsize=16, weight="bold")
    fig.text(0.09, 0.846, "Qwen3-4B    ·    Seed 20261207    ·    640 replies per rollout", color="#486175")
    ax.set(xlim=(-2, 252), ylim=(0.48, 0.99), xticks=range(0, 251, 50), yticks=[0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("Optimizer steps completed before sampling", color=ink, labelpad=12)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#e3ebef")
    ax.tick_params(colors=ink, length=0, pad=8)
    ax.plot(curve.keys(), curve.values(), "o-", color=blue, markersize=3.5, lw=1.4, label="Rollout mean")
    for end, avg in windows(curve).items():
        ax.hlines(avg, end - 50, end - 1, color=teal, lw=3, label="50-step mean" if end == 50 else None)
    for step in (100, 200):
        value = curve[step]
        ax.vlines(step, 0.48, value, color="#8c9ca5", lw=1, linestyles="dashed")
        ax.scatter(step, value, s=65, color=ink, edgecolor="white", zorder=4)
        ax.annotate(
            f"Step {step}   {value:.3f}",
            (step, value),
            xytext=(-5, 26),
            textcoords="offset points",
            ha="right",
            color=ink,
            weight="bold",
        )
    ax.legend(loc="upper left", frameon=False, labelcolor=ink)
    fig.savefig("docs/experiment/2026-12-14_grpo_curve.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    cfg = config.load("legacy/v5/configs/grpo.yaml")
    schedule = plan(cfg)
    if (schedule["generations"], schedule["updates_per_generation"], schedule["replies"]) != (50, 5, 32000):
        raise ValueError("Expected the 250-update Table 2 schedule")
    run = config.load("legacy/v5/configs/performance.yaml")["performance"]["process"]["ours_run"]
    runs = Path(cfg["paths"]["runs"])
    curve = rewards(runs / run, schedule, 245)
    state = read_json(Path(cfg["paths"]["checkpoints"]) / run / "grpo" / "state.json")
    # TRL emits rollout metrics in the log for the first update that uses them.
    logs = {r["step"] - 1: r for r in state["log_history"] if "reward" in r}
    if state["global_step"] != 250 or logs.keys() != curve.keys():
        raise ValueError("Incomplete or misaligned trainer history")
    for s, value in curve.items():
        if not isclose(logs[s]["reward"], value, abs_tol=1e-6):
            raise ValueError(f"Reward mismatch at policy step {s}")
    print("Updates | Reward | Share of groups with equal rewards | Mean reply tokens")
    for end, avg in windows(curve).items():
        block = [logs[s] for s in range(end - 50, end, 5)]
        tied = mean(r["frac_reward_zero_std"] for r in block)
        length = mean(r["completions/mean_length"] for r in block)
        print(f"{end - 49:3d}-{end:3d}   {avg:.6f}   {tied:.2%}   {length:.2f}")
    print("Run | Step 100 | Step 200 | Updates 51-100 | Updates 151-200")
    for name in ("original", "seed2", "seed3"):
        values = curve
        if name != "original":
            other = config.load(f"legacy/v5/configs/grpo_{name}_567.yaml")
            root = runs / other["run"]
            if read_json(root / "schedule.json")["result"] != schedule:
                raise ValueError(f"Different training examples in {root}")
            values = rewards(root, schedule, 200)
        means = windows(values)
        print(name, values[100], values[200], means[100], means[200])
    draw(curve)


if __name__ == "__main__":
    main()
