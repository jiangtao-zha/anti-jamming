"""Draw the four Scheme D frozen-evaluation figures using recorded evidence."""

import argparse
from pathlib import Path

import numpy as np

from scripts.agent_workflow import read_json
from scripts.chapter4.plot import label, plt, save, style
from scripts.office_scheme_d_hybrid_v7 import csv_rows


JOINT, STANDARD, ORIGINAL, THEORY = "#1b6a71", "#647da3", "#24486e", "#5a6371"
BIAS_ORDER = ("D", "B", "A", "C", "E")
BIAS_LABELS = ("−10%", "−5%", "0% (A)", "+5%", "+10%")


def training(run, out):
    rows = csv_rows(run / "historical_training.csv")
    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    label(fig, "Original training reward", "V6 sampling logs · five paired seeds · 50-episode windows")
    fig.subplots_adjust(top=.84, left=.10, right=.96, bottom=.15)
    for method, name, color in (("cppo", "Joint CPPO", JOINT), ("standard-ppo", "Standard PPO", STANDARD)):
        data = [r for r in rows if r["method"] == method]
        episodes = sorted({int(r["episode"]) for r in data})
        series = np.array([[float(r["sampled_reward"]) for r in data if int(r["episode"]) == e]
                           for e in episodes])
        mean, sd = series.mean(axis=1), series.std(axis=1, ddof=1)
        ax.plot(episodes, mean, color=color, linewidth=2, label=name)
        ax.fill_between(episodes, mean - sd, mean + sd, color=color, alpha=.13, linewidth=0)
    ax.set(xlabel="Training episode", ylabel="Mean sampled reward per step", xlim=(50, 3000))
    style(ax)
    ax.legend(frameon=False, loc="lower right", title="Mean ± seed SD")
    save(out, "01_training_reward", fig)


def comparisons(summary, out):
    order = ("A", "B", "C", "D", "E", "joint")
    rows = summary["scores"]
    rewards = [rows[g]["reward"]["mean"] for g in order]
    sd = [rows[g]["reward"]["sd"] for g in order]
    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    label(fig, "Reward under fixed budget bias", "A is the original baseline · error bars show sample SD across five seeds")
    fig.subplots_adjust(top=.85, left=.10, right=.96, bottom=.15)
    x = np.arange(len(order))
    ax.bar(x, rewards, yerr=sd, width=.59, capsize=4, color=[ORIGINAL, *([STANDARD] * 4), JOINT])
    theory = summary["theory"]["same_test_realized"]
    ax.axhline(theory, color=THEORY, linestyle="--", linewidth=1.2)
    ax.text(-.45, theory + .015, f"Analytical reference on the same test · {theory:.3f}",
            color=THEORY, fontsize=9)
    ax.set_xticks(x, ["A · 0%", "B · −5%", "C · +5%", "D · −10%", "E · +10%", "Joint CPPO"])
    ax.set(ylabel="Mean reward per step", ylim=(0, .86))
    for i, (reward, spread) in enumerate(zip(rewards, sd, strict=True)):
        ax.text(i, reward + spread + .018, f"{reward:.3f}", fontsize=9, ha="center")
    style(ax)
    save(out, "02_reward_comparison", fig)


def sensitivity(summary, out):
    rows, effects = summary["scores"], summary["paired"]
    x = (-10, -5, 0, 5, 10)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5))
    label(fig, "Sensitivity to the fixed budget prior", "Identical evaluation cases and frozen route policies")
    fig.subplots_adjust(top=.83, left=.08, right=.97, bottom=.16, wspace=.37)
    left.plot(x, [rows[g]["reward"]["mean"] for g in BIAS_ORDER], marker="o",
              color=STANDARD, linewidth=2, label="Standard PPO")
    left.axhline(rows["joint"]["reward"]["mean"], color=JOINT, linestyle="--", label="Joint CPPO mean")
    left.scatter(0, rows["A"]["reward"]["mean"], edgecolor="white", color=ORIGINAL, zorder=5, s=80)
    left.set(ylabel="Mean reward per step")
    left.legend(frameon=False, loc="lower right", fontsize=9)
    right.plot(x, [effects[g]["standard_budget_only_vs_a"]["mean"] for g in BIAS_ORDER], marker="o",
               color=STANDARD, linewidth=2, label="Standard PPO vs A")
    right.plot(x, [effects[g]["cppo_minus_standard"]["mean"] for g in BIAS_ORDER], marker="D",
               color=JOINT, linewidth=2, label="Joint CPPO vs Standard PPO")
    right.axhline(0, color=THEORY, linewidth=1)
    right.set(ylabel="Paired reward difference")
    right.legend(frameon=False, loc="upper right", fontsize=9)
    for ax in (left, right):
        ax.set_xticks(x, BIAS_LABELS)
        ax.set_xlabel("Fixed budget bias")
        style(ax)
    save(out, "03_signed_bias_response", fig)


def stability(run, out):
    rows = csv_rows(run / "per_seed_metrics.csv")
    values = {(r["group"], int(r["seed"])): float(r["reward"]) for r in rows}
    seeds = sorted({int(r["seed"]) for r in rows})
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    label(fig, "Reward across the five paired seeds", "All seeds on the same new held-out trajectory bank")
    fig.subplots_adjust(top=.84, left=.10, right=.96, bottom=.17)
    colors = {"A": ORIGINAL, "B": "#8e91a7", "C": "#627da5", "D": "#ac7d6d", "E": "#b77e32"}
    for g, bias in zip(BIAS_ORDER, BIAS_LABELS, strict=True):
        ax.plot(seeds, [values[g, seed] for seed in seeds], color=colors[g],
                marker=".", linestyle="-" if g == "A" else "--", linewidth=1.35,
                label=f"Standard PPO · {bias}")
    ax.plot(seeds, [values["joint", seed] for seed in seeds], color=JOINT, marker="o",
            linewidth=2.4, label="Joint CPPO", zorder=4)
    ax.set_xticks(seeds, [f"{seed} / {1701 + seed - 42}" for seed in seeds])
    ax.set(xlabel="Initialization seed / training trajectory seed", ylabel="Mean reward per step", ylim=(.50, .74))
    style(ax)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.005), ncol=3, fontsize=8)
    fig.subplots_adjust(top=.76)
    save(out, "04_paired_seed_stability", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    out = run / "figures"
    out.mkdir(exist_ok=True)
    summary = read_json(run / "summary.json")
    training(run, out)
    comparisons(summary, out)
    sensitivity(summary, out)
    stability(run, out)
    print("Saved four figures as PNG and PDF.")


if __name__ == "__main__":
    main()
