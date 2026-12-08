"""Plot the Scheme D joint-action training, holdout and parameter scan."""

import argparse
from pathlib import Path

import numpy as np

from scripts.benchmark_ticket_routing import CORRECT_DESK, TICKETS
from scripts.chapter4.plot import label, plt, read, save, style
from scripts.office_hybrid_resources import DEFAULT_MINUTES


STYLES = {
    "joint-cppo": ("Joint CPPO", "#216695", "o"),
    "discrete-cppo": ("Discrete CPPO", "#08775d", "s"),
    "standard-ppo": ("Standard PPO", "#a66117", "^"),
}


def training(run, out):
    rows = read(run / "training_curves.csv")
    episodes = sorted({int(row["episode"]) for row in rows})
    seeds = sorted({int(row["seed"]) for row in rows})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    label(fig, "Scheme D · PPO training",
          "Each window summarizes 100 episodes of sampled actions. Shading shows ±1 sample SD across the three seeds.")
    for ax, key, title, y in zip(axes, ("reward", "route_accuracy", "completion"),
                                ("Reward", "Correct department", "Work completed"),
                                ("Reward per step", "Correct routing", "Completion rate"), strict=True):
        for policy, (name, color, marker) in STYLES.items():
            by_seed = np.array([[float(r[key]) for r in rows if r["policy"] == policy and int(r["seed"]) == seed]
                                for seed in seeds])
            line, spread = by_seed.mean(axis=0), by_seed.std(axis=0, ddof=1)
            ax.plot(episodes, line, color=color, marker=marker, markevery=4, ms=3.5, lw=1.5, label=name)
            ax.fill_between(episodes, line - spread, line + spread, color=color, alpha=.13)
        ax.set(title=title, xlabel="Training episodes", ylabel=y, xticks=[500, 1000, 2000, 3000])
        style(ax, percent=key != "reward")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", frameon=False, ncol=3)
    fig.subplots_adjust(left=.065, right=.98, top=.78, bottom=.25, wspace=.35)
    save(out, "01_training_curves", fig)


def heldout(run, out):
    rows = read(run / "heldout_metrics.csv")
    budgets = read(run / "budget_by_ticket.csv")
    seeds = sorted({int(row["seed"]) for row in rows})
    fig, (reward, minutes) = plt.subplots(1, 2, figsize=(12, 4.9))
    label(fig, "Scheme D · Held-out reward and reserved capacity",
          "All policies face the same 3,056 tickets. The budget reference is the fixed reservation for the correct desk.")
    for i, (policy, (name, color, marker)) in enumerate(STYLES.items()):
        entries = {int(r["seed"]): float(r["reward"]) for r in rows if r["policy"] == policy}
        reward.scatter(np.array(seeds) + .10 * (i - 1), [entries[seed] for seed in seeds],
                       color=color, marker=marker, s=45, label=name)
    reward.set(title="Reward by paired seed", ylabel="Reward per step", xlabel="Initialization seed", xticks=seeds)
    reward.legend(frameon=False)

    position = np.arange(len(TICKETS))
    minutes.scatter(position, DEFAULT_MINUTES[CORRECT_DESK], color="#555c67", marker="D", s=38, label="Fixed budget")
    for i, seed in enumerate(seeds):
        entries = {r["ticket"]: float(r["budget_minutes"]) for r in budgets
                   if r["policy"] == "joint-cppo" and int(r["seed"]) == seed}
        minutes.scatter(position + (-.15 + .15 * i), [entries[ticket] for ticket in TICKETS],
                        color=STYLES["joint-cppo"][1], s=43, marker=("o", "v", "P")[i], label=f"Joint, seed {seed}")
    minutes.set(title="Reserved minutes by ticket", ylabel="Minutes per ticket")
    minutes.set_xticks(position, ["Expense", "Leave", "Building\naccess", "Contract", "Account"])
    minutes.legend(loc="upper left", frameon=False, ncol=2, fontsize=8.5)
    for ax in (reward, minutes):
        style(ax)
    fig.subplots_adjust(left=.075, right=.975, top=.77, bottom=.17, wspace=.25)
    save(out, "02_heldout_and_budget", fig)


def parameter_scan(run, out):
    records = read(run / "preflight" / "parameter_scan.csv")
    fig, grid = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True)
    label(fig, "Scheme D · Capacity stress test",
          "Median work requirement, correct department. The dotted line marks the fixed reservation.")
    axes = list(grid.flat)
    for i, ticket in enumerate(TICKETS):
        ax = axes[i]
        rows = [r for r in records if r["ticket"] == ticket and r["correct_department"] == "True"]
        x = [float(r["budget_minutes"]) for r in rows]
        y = [float(r["reward"]) for r in rows]
        ax.plot(x, y, "o-", ms=2.2, lw=1.4, color="#216695")
        ax.axvline(DEFAULT_MINUTES[CORRECT_DESK[i]], color="#687587", lw=1, linestyle=":")
        ax.set(title=ticket.title(), xlabel="Reserved minutes")
        if i % 3 == 0:
            ax.set_ylabel("Step reward")
        style(ax)
    fig.delaxes(axes[-1])
    fig.subplots_adjust(left=.085, right=.975, top=.84, bottom=.105, hspace=.58, wspace=.20)
    save(out, "03_parameter_effect", fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    output = run / "plots"
    output.mkdir(exist_ok=True)
    training(run, output)
    heldout(run, output)
    parameter_scan(run, output)
