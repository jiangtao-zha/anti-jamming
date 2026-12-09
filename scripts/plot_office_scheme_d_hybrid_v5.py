"""Plot the Scheme D combination, stability interventions and locked test parameters."""

import argparse
from pathlib import Path

import numpy as np

from scripts import office_scheme_d_hybrid_v5 as trial
from scripts.agent_workflow import read_json
from scripts.benchmark_ticket_routing import TICKETS
from scripts.chapter4.plot import label, plt, read, save, style


NAMES = {trial.HEAD: "V4 head LR", trial.SPLIT: "V4 split clip", trial.STANDARD: "Standard PPO",
         trial.COMBO: "Combined CPPO", "rollout-16": "Rollout 16", "kl-penalty": "KL penalty",
         "lr-decay": "LR decay", "grad-clip": "Tighter clip"}
COLORS = {trial.HEAD: "#707987", trial.SPLIT: "#986306", trial.STANDARD: "#49556b",
          trial.COMBO: "#216695", "rollout-16": "#08775d", "kl-penalty": "#974b84",
          "lr-decay": "#be6719", "grad-clip": "#277e8c"}
SEEDS = (42, 43, 44)
MARKERS = ("o", "s", "^")


def convergence(results, summary, plots):
    rows = read(results / "training_curves.csv")
    episodes = sorted({int(row["episode"]) for row in rows})
    reference = summary["stage_1"]["reference"]
    panels = ((trial.HEAD, trial.SPLIT, trial.STANDARD, trial.COMBO), (reference, *trial.CHANGES, trial.STANDARD))
    fig, axes = plt.subplots(1, 2, figsize=(13.1, 4.9), sharey=True)
    label(fig, "Scheme D · Training reward through 3000 episodes",
          "Each point is a 100-episode average across three paired seeds. Shading is ±1 sample SD for the reference.")
    for ax, group, title in zip(axes, panels, ("Combination check", "Single-variable stability study"), strict=True):
        for arm in group:
            series = np.array([[float(r["reward"]) for r in rows if r["arm"] == arm and int(r["seed"]) == seed]
                               for seed in SEEDS])
            avg, sd = series.mean(axis=0), series.std(axis=0, ddof=1)
            line = ":" if arm == trial.STANDARD else ("--" if arm in (trial.HEAD, trial.SPLIT) else "-")
            ax.plot(episodes, avg, color=COLORS[arm], linestyle=line, marker="o" if arm == reference else None,
                    markevery=4, ms=3.3, lw=1.5, label=NAMES[arm])
            if arm == reference:
                ax.fill_between(episodes, avg - sd, avg + sd, color=COLORS[arm], alpha=.12)
        ax.set(title=title, xlabel="Training episodes", xticks=[500, 1000, 2000, 3000])
        ax.legend(frameon=False, ncol=2 if len(group) > 4 else 1, fontsize=8.5, loc="lower right")
        style(ax)
    axes[0].set_ylabel("Reward per step")
    fig.subplots_adjust(left=.086, right=.966, bottom=.19, top=.78, wspace=.18)
    save(plots, "01_training_reward", fig)


def stability(results, summary, plots):
    rows = read(results / "stability_by_seed.csv")
    names = (summary["stage_1"]["reference"], *trial.CHANGES)
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.2))
    label(fig, "Scheme D · Stability on the independent validation bank",
          "The reward mean, worst seed and dispersion use greedy validation. Late drops use sampled training rewards.")
    x = np.arange(len(names))
    avg = [summary["validation"][arm]["reward"]["mean"] for arm in names]
    low = [summary["validation"][arm]["reward"]["min"] for arm in names]
    sd = [summary["validation"][arm]["reward"]["sd"] for arm in names]
    fixed = summary["validation"][trial.STANDARD]["reward"]["mean"]
    axes[0, 0].scatter(x - .10, avg, color="#216695", marker="o", label="Mean", s=38)
    axes[0, 0].scatter(x + .10, low, color="#a66117", marker="v", label="Worst seed", s=38)
    axes[0, 0].axhline(fixed, lw=.9, linestyle="--", color="#49556b", label="Standard PPO")
    axes[0, 0].set(title="Validation reward level", ylabel="Reward per step")
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    axes[0, 1].bar(x, sd, color=[COLORS[a] for a in names], width=.48)
    axes[0, 1].set(title="Cross-seed spread", ylabel="Sample SD of reward")
    for ax, field, title in (
        (axes[1, 0], "late_reward_drop", "Late training drop"),
        (axes[1, 1], "budget_only_gain", "Parameter gain at the same strategy"),
    ):
        for j, (seed, marker) in enumerate(zip(SEEDS, MARKERS, strict=True)):
            lookup = {r["arm"]: float(r[field]) for r in rows if int(r["seed"]) == seed}
            ax.scatter(x + .16 * (j - 1), [lookup[arm] for arm in names],
                       marker=marker, color=("#216695", "#08775d", "#a66117")[j], s=36, label=f"Seed {seed}")
        if field == "budget_only_gain":
            ax.axhline(0, lw=.9, color="#687587")
        ax.set(title=title, ylabel="Reward per step")
    for ax in axes.flat:
        ax.set_xticks(x, [NAMES[a] for a in names], fontsize=8)
        style(ax)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="lower center", frameon=False, ncol=3)
    fig.subplots_adjust(left=.094, right=.969, top=.84, bottom=.15, wspace=.29, hspace=.40)
    save(plots, "02_stability", fig)


def parameters(results, summary, theory, plots):
    rows = read(results / "test_state_parameters.csv")
    score = read(results / "test_metrics.csv")
    arm = summary["locked_arm"]
    fig, (states, rewards) = plt.subplots(1, 2, figsize=(12.9, 4.95))
    label(fig, "Scheme D · Locked policy and final parameter quality",
          "Original test trajectories. The theoretical reference conditions on the category's work-time distribution.")
    x = np.arange(len(TICKETS))
    states.scatter(x + .21, [float(row["optimum_minutes"]) for row in theory], marker="D", s=42,
                   color="#986306", label="Theoretical optimum")
    standard = {(r["category"], int(r["seed"])): float(r["minutes"]) for r in rows if r["arm"] == trial.STANDARD}
    states.scatter(x + .04, [standard[(name, SEEDS[0])] for name in TICKETS], marker="s", s=36,
                   color=COLORS[trial.STANDARD], label="Standard PPO")
    for j, (seed, marker) in enumerate(zip(SEEDS, MARKERS, strict=True)):
        by_category = {r["category"]: r for r in rows if r["arm"] == arm and int(r["seed"]) == seed}
        for i, name in enumerate(TICKETS):
            row = by_category[name]
            states.scatter(x[i] - .40 + .12 * j, float(row["minutes"]), color=COLORS[arm],
                           marker=marker if row["correct"] == "True" else "x", s=37,
                           label=f"CPPO · {seed}" if i == 0 else None)
    states.set(title="Reserved minutes by state", ylabel="Minutes", xlim=(-.65, len(x)-.55))
    states.set_xticks(x, ["Expense", "Leave", "Building\naccess", "Contract", "Account"])
    states.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")

    for offset, method in ((-.07, arm), (.07, trial.STANDARD)):
        values = {int(row["seed"]): float(row["reward"]) for row in score if row["arm"] == method}
        rewards.scatter(np.array(SEEDS) + offset, [values[s] for s in SEEDS], s=44,
                        color=COLORS[method], marker="o" if method == arm else "s", label=NAMES[method])
    rewards.axhline(summary["theory"]["realized_on_test"], color="#986306", linestyle="--",
                    lw=1.1, label="Theoretical policy")
    rewards.set(title="Final test reward per seed", ylabel="Reward per step", xlabel="Initialization seed",
                xticks=SEEDS, xlim=(41.75, 44.25))
    rewards.legend(frameon=False, fontsize=8.5, loc="center right")
    for ax in (states, rewards):
        style(ax)
    fig.subplots_adjust(left=.083, right=.967, top=.78, bottom=.18, wspace=.285)
    save(plots, "03_final_parameters", fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    results = run / "evaluation"
    plots = run / "plots"
    plots.mkdir(exist_ok=True)
    summary = read_json(results / "summary.json")
    convergence(results, summary, plots)
    stability(results, summary, plots)
    parameters(results, summary, read(run / "theoretical_optima.csv"), plots)
