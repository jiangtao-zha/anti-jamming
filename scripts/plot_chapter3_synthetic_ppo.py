"""Plot training rewards and held-out budgets from the synthetic PPO experiment."""

import argparse
from pathlib import Path

import numpy as np

from scripts.chapter4.plot import label, plt, read, save, style


METHODS = {
    "joint_ppo": ("Joint PPO", "#216695"),
    "fixed_budget_ppo": ("Fixed-budget PPO", "#08775d"),
    "known_work_rule": ("Known-work rule", "#986306"),
}


def plot(run):
    learning = read(run / "learning.csv")
    heldout = read(run / "heldout.csv")
    steps = sorted({int(row["steps"]) for row in learning})
    seeds = sorted({int(row["seed"]) for row in learning})
    fig, (reward, budget) = plt.subplots(1, 2, figsize=(11, 4.65))
    label(fig, "Joint-action PPO on synthetic office tickets",
          "Training uses sampled actions. Held-out evaluation uses deterministic actions on the same tickets.")
    for method in ("joint_ppo", "fixed_budget_ppo"):
        name, color = METHODS[method]
        series = np.array([[float(row["reward"]) for row in learning
                            if row["method"] == method and int(row["seed"]) == seed]
                           for seed in seeds])
        mid, spread = series.mean(axis=0), series.std(axis=0, ddof=1)
        reward.plot(steps, mid, "o-", markevery=5, ms=3.5, lw=1.5, color=color, label=name)
        reward.fill_between(steps, mid - spread, mid + spread, color=color, alpha=0.13)
    reward.set(title="Training reward (mean ± 1 SD)", xlabel="Interaction steps", ylabel="Reward per step")
    reward.legend(frameon=False, loc="lower right")

    for index, case in enumerate(("short request", "long request")):
        for method, (name, color) in METHODS.items():
            rows = [row for row in heldout if row["method"] == method and row["case"] == case]
            if method == "joint_ppo":
                choices = [np.mean([float(row["budget"]) for row in rows if int(row["seed"]) == seed])
                           for seed in seeds]
                x, marker = index + np.linspace(-0.18, 0.0, len(choices)), "o"
            else:
                choices = [np.mean([float(row["budget"]) for row in rows])]
                x, marker = [index + (0.15 if method == "fixed_budget_ppo" else 0.29)], (
                    "s" if method == "fixed_budget_ppo" else "D"
                )
            budget.scatter(x, choices, color=color, marker=marker, s=43, label=name if index == 0 else None)
    budget.set(title="Budget on held-out tickets", ylabel="Reserved work units", xlim=(-0.45, 1.52), ylim=(2.5, 9.4))
    budget.set_xticks([0.05, 1.05], ["Short request", "Long request"])
    budget.legend(frameon=False, loc="lower right")
    for axis in (reward, budget):
        style(axis)
    fig.subplots_adjust(left=0.084, right=0.975, top=0.80, bottom=0.17, wspace=0.26)
    save(run, "training_and_budget", fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    plot(parser.parse_args().run)
