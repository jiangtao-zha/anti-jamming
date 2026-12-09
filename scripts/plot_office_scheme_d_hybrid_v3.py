"""Plot the sealed Scheme D reward, parameter and per-seed comparisons."""

import argparse
from pathlib import Path

import numpy as np

from scripts.agent_workflow import read_json
from scripts.benchmark_ticket_routing import TICKETS
from scripts.chapter4.plot import label, plt, read, save, style


METHODS = {"joint-cppo": ("Joint CPPO", "#216695", "o"),
           "standard-ppo": ("Standard PPO", "#08775d", "s")}
REFERENCE = "#986306"
SEED_MARKERS = ("o", "v", "P")


def convergence(final, output):
    rows = read(final / "training_curves.csv")
    episodes = sorted({int(r["episode"]) for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    label(fig, "Scheme D · Training reward", "100-episode windows. Shading spans ±1 sample SD across seeds.")
    for method, (name, color, marker) in METHODS.items():
        matrix = np.array([[float(r["reward"]) for r in rows if r["method"] == method and int(r["seed"]) == seed]
                           for seed in seeds])
        y, spread = matrix.mean(axis=0), matrix.std(axis=0, ddof=1)
        ax.plot(episodes, y, color=color, marker=marker, markevery=3, lw=1.6, ms=4.0, label=name)
        ax.fill_between(episodes, y - spread, y + spread, color=color, alpha=.14)
    ax.set(xlabel="Training episodes", ylabel="Reward per step", xticks=[100, 500, 1000, 1500, 2000, 2500, 3000])
    ax.legend(frameon=False, loc="lower right")
    style(ax)
    fig.subplots_adjust(left=.11, right=.969, top=.83, bottom=.18)
    save(output, "01_training_reward", fig)


def parameters(final, output):
    rows = read(final / "state_parameters.csv")
    fig, ax = plt.subplots(figsize=(10.35, 5.15))
    label(fig, "Scheme D · Reserved minutes by state",
          "Ages 1–3 share a budget in each category. Joint CPPO's contract budgets are for incorrectly selected desks.")
    x = np.arange(len(TICKETS))
    for method, (name, color, marker), offset in (
        ("theoretical", ("Theoretical optimum", REFERENCE, "D"), .23),
        ("standard-ppo", METHODS["standard-ppo"], .06),
    ):
        series = [next(float(r["minutes"]) for r in rows if r["category"] == kind and r["method"] == method)
                  for kind in TICKETS]
        ax.scatter(x + offset, series, color=color, marker=marker, s=52, label=name)
    for i, seed in enumerate(sorted({r["seed"] for r in rows if r["method"] == "joint-cppo"})):
        values = [next(float(r["minutes"]) for r in rows if (r["category"], r["method"], r["seed"]) ==
                       (kind, "joint-cppo", seed)) for kind in TICKETS]
        ax.scatter(x - .35 + .115 * i, values, label=f"Joint CPPO · {seed}", color=METHODS["joint-cppo"][1],
                   marker=SEED_MARKERS[i], s=44)
    ax.set(xlabel="Category", ylabel="Reserved minutes", xlim=(-.6, 4.5))
    ax.set_xticks(x, ["Expense", "Leave", "Building access", "Contract", "Account"])
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.42))
    style(ax)
    fig.subplots_adjust(left=.085, right=.97, top=.83, bottom=.32)
    save(output, "02_state_parameters", fig)


def performance(final, output):
    rows = read(final / "seed_performance.csv")
    result = read_json(final / "results.json")
    theory = result["theoretical"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.55), sharey=True)
    label(fig, "Scheme D · Paired rewards and theoretical optimum",
          "Left shows realized test rewards. Right averages the known distribution with equal category weights.")
    seeds = sorted({int(r["seed"]) for r in rows})
    for ax, metric, bound, title in zip(
        axes, ("reward", "expected_reward"), (theory["optimum_on_test"]["reward"], theory["expected_best"]),
        ("Original test sample", "Expected under the model"), strict=True,
    ):
        for i, (method, (name, color, marker)) in enumerate(METHODS.items()):
            items = {int(r["seed"]): float(r[metric]) for r in rows if r["method"] == method}
            ax.scatter(np.array(seeds) + .08 * (2 * i - 1), [items[s] for s in seeds],
                       color=color, marker=marker, s=42, label=name)
        ax.axhline(bound, color=REFERENCE, linestyle="--", lw=1.3, label="Theoretical policy")
        ax.set(title=title, xticks=seeds, xlabel="Initialization seed", ylabel="Reward per step",
               xlim=(seeds[0]-.27, seeds[-1]+.27))
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", frameon=False, ncol=3)
    fig.subplots_adjust(left=.08, right=.97, top=.78, bottom=.24, wspace=.37)
    save(output, "03_seed_performance", fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    plots = run / "plots"
    plots.mkdir(exist_ok=True)
    convergence(run / "final", plots)
    parameters(run / "final", plots)
    performance(run / "final", plots)
