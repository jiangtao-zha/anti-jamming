"""Plot the Scheme D single-variable training curves and independent validation."""

import argparse
from pathlib import Path

from matplotlib.lines import Line2D
import numpy as np

from scripts.benchmark_ticket_routing import TICKETS
from scripts.chapter4.plot import label, plt, read, save, style
from scripts.office_scheme_d_hybrid_v4 import ARMS, BASELINE, STANDARD


NAMES = {
    BASELINE: "V2 joint", STANDARD: "Standard", "head-lr": "Head LR",
    "decay-std": "Decay", "freeze-bn": "Frozen BN", "split-clip": "Split clip",
}
STYLES = {
    BASELINE: ("#555c67", "--"), STANDARD: ("#08775d", ":"), "head-lr": ("#216695", "-"),
    "decay-std": ("#a66117", "-"), "freeze-bn": ("#86529a", "-"), "split-clip": ("#257e83", "-"),
}
SEED_STYLES = (("#216695", "o"), ("#08775d", "s"), ("#a66117", "^"))


def training(evaluation, plots):
    rows = read(evaluation / "training_curves.csv")
    episodes = sorted({int(r["episode"]) for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.4), sharex=True, sharey=True)
    label(fig, "Scheme D · Training reward by single change",
          "Mean of three seeds in 100-episode windows. The shaded region is ±1 sample SD for the modified CPPO.")
    for ax, arm in zip(axes.flat, ARMS, strict=True):
        for method in (BASELINE, STANDARD, arm):
            values = np.array([[float(r["reward"]) for r in rows if r["arm"] == method and int(r["seed"]) == seed]
                               for seed in seeds])
            mid, spread = values.mean(axis=0), values.std(axis=0, ddof=1)
            color, line = STYLES[method]
            ax.plot(episodes, mid, linestyle=line, color=color, lw=1.55, marker="o" if method == arm else None,
                    markevery=4, ms=3.2)
            if method == arm:
                ax.fill_between(episodes, mid - spread, mid + spread, color=color, alpha=.12)
        ax.set(title=NAMES[arm], xticks=[500, 1000, 2000, 3000])
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Reward per step")
    for ax in axes[-1]:
        ax.set_xlabel("Training episodes")
    fig.legend(handles=[Line2D([], [], color=STYLES[arm][0], linestyle=STYLES[arm][1], label=NAMES[arm])
                        for arm in (BASELINE, STANDARD)], loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(top=.85, left=.095, right=.974, bottom=.14, hspace=.32, wspace=.21)
    save(plots, "01_training_reward", fig)


def ablations(evaluation, plots):
    val = read(evaluation / "validation_metrics.csv")
    paired = read(evaluation / "paired_validation.csv")
    late = read(evaluation / "late_training.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.4))
    label(fig, "Scheme D · Independent validation and training stability",
          "The two reward panels use paired differences on the same validation trajectories.")
    panels = (
        (paired, "reward_gain_vs_v2", "Validation reward gain vs V2 joint", "Reward per step", True, False),
        (val, "budget_only_gain", "Learned budget gain with the same routing", "Reward per step", True, False),
        (val, "route_accuracy", "Validation strategy accuracy", "Correct selections", False, True),
        (late, "late_reward_drop", "Late training reward drop", "Late peak to final window", False, False),
    )
    for ax, (table, field, title, ylabel, zero, percent) in zip(axes.flat, panels, strict=True):
        seeds = sorted({int(r["seed"]) for r in table})
        methods = ARMS if field == "reward_gain_vs_v2" else (BASELINE, *ARMS, STANDARD)
        for i, (seed, (color, marker)) in enumerate(zip(seeds, SEED_STYLES, strict=True)):
            lookup = {r["arm"]: float(r[field]) for r in table if int(r["seed"]) == seed}
            x = np.arange(len(methods)) + .18 * (i - 1)
            ax.scatter(x, [lookup[m] for m in methods], color=color, s=35, marker=marker, label=str(seed))
        if zero:
            ax.axhline(0.0, color="#687587", lw=.9)
        ax.set(title=title, ylabel=ylabel)
        ax.set_xticks(np.arange(len(methods)), [NAMES[arm] for arm in methods], fontsize=8)
        style(ax, percent=percent)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, title="Seed")
    fig.subplots_adjust(top=.85, bottom=.14, left=.093, right=.973, hspace=.38, wspace=.27)
    save(plots, "02_ablation_comparison", fig)


def parameters(evaluation, plots):
    records = read(evaluation / "validation_state_parameters.csv")
    methods = (BASELINE, STANDARD, *ARMS)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.0))
    label(fig, "Scheme D · Reserved minutes in the five states",
          "Crosses indicate incorrect strategy selections. Each category shares the same decision at the three run ages.")
    for i, (ax, state) in enumerate(zip(axes.flat, TICKETS)):
        table = [r for r in records if r["category"] == state]
        best = float(table[0]["optimum_minutes"])
        ax.axhline(best, color="#986306", linestyle="--", lw=1.2)
        for x, arm in enumerate(methods):
            by_seed = sorted((r for r in table if r["arm"] == arm), key=lambda r: int(r["seed"]))
            for j, (row, (color, marker)) in enumerate(zip(by_seed, SEED_STYLES, strict=True)):
                ax.scatter(x + .18 * (j - 1), float(row["minutes"]), color=color,
                           marker=marker if row["correct"] == "True" else "x", s=31)
        ax.set(title=state.title(), xlim=(-.55, len(methods) - .45))
        ax.set_xticks(range(len(methods)), [NAMES[arm] for arm in methods], fontsize=7.5)
        if i % 3 == 0:
            ax.set_ylabel("Minutes")
        style(ax)
    legend = axes.flat[-1]
    legend.axis("off")
    legend.legend(handles=[
        *(Line2D([], [], color=color, marker=marker, linestyle="None", label=f"Seed {seed}")
          for seed, (color, marker) in zip((42, 43, 44), SEED_STYLES, strict=True)),
        Line2D([], [], color="#555c67", marker="x", linestyle="None", label="Incorrect selection"),
        Line2D([], [], color="#986306", linestyle="--", label="Theoretical optimum"),
    ], loc="center", frameon=False)
    fig.subplots_adjust(top=.845, bottom=.095, left=.078, right=.975, hspace=.36, wspace=.24)
    save(plots, "03_state_parameters", fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    output = run / "plots"
    output.mkdir(exist_ok=True)
    training(run / "evaluation", output)
    ablations(run / "evaluation", output)
    parameters(run / "evaluation", output)
