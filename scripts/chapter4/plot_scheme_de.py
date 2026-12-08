"""Plot the sealed C/D/E dynamics and D/E paired compensation comparisons."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.ticker import PercentFormatter

from scripts.chapter4 import office_dynamics_de as dynamics, scheme_c as study, scheme_de
from scripts.chapter4.plot import label, plt, read, save, style
from scripts.chapter4.plot_scheme_c import OBS_LABEL, PALETTE, compare_points, indexed, training


ENV_COLORS = {"C": "#676f80", "D": "#216695", "E": "#08775d"}


def flow_patterns(root, out):
    rows = read(root / "empirical_transitions.csv")
    lengths = read(root / "run_lengths.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11.3, 6.8))
    label(fig, "Office dynamics at a matched long-run switch rate",
          "Top: empirical category transition matrices. Bottom: durations of completed runs.")
    for column, (name, color) in enumerate(ENV_COLORS.items()):
        grid = np.array([float(r["empirical_conditional"]) for r in rows if r["environment"] == name]).reshape(5, 5)
        ax = axes[0, column]
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=0.76)
        for i, j in np.ndindex(grid.shape):
            ax.text(j, i, f"{grid[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if grid[i, j] > 0.47 else "#183044")
        ax.set(title=f"Scheme {name}", xticks=range(5), yticks=range(5), xlabel="Next category")
        if column == 0:
            ax.set_ylabel("Current category")
        ax = axes[1, column]
        values = [r for r in lengths if r["environment"] == name]
        theory = np.array([float(r["theory"]) for r in values[:12]] + [sum(float(r["theory"]) for r in values[12:])])
        actual = [float(r["simulated"]) for r in values[:12]] + [sum(float(r["simulated"]) for r in values[12:])]
        x = np.arange(1, 14)
        ax.bar(x, actual, color=color, alpha=0.46, label="Simulated", width=0.7)
        ax.scatter(x, theory, color=color, s=17, label="Exact", zorder=3)
        ax.set(xticks=[1, 2, 3, 4, 7, 10, 13], xticklabels=["1", "2", "3", "4", "7", "10", ">12"],
               xlabel="Consecutive steps in one category", ylim=(0, 0.86))
        style(ax, percent=True)
        if column == 0:
            ax.set_ylabel("Share of runs")
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.84, bottom=0.17, wspace=0.30, hspace=0.49)
    save(out, "01_dynamics_patterns", fig)


def history_predictions(root, out):
    rows = indexed(root / "history_prediction.csv", ("environment", "history", "source"))
    fig, axes = plt.subplots(2, 3, figsize=(10.9, 6.5), sharex=True)
    label(fig, "Can recent history change the best next-category prediction?",
          "All forecasts score the same stationary target positions. Frequency models use a separate fit bank.")
    for col, (name, color) in enumerate(ENV_COLORS.items()):
        for row, metric in enumerate(("accuracy", "nll")):
            ax = axes[row, col]
            for source, series, linestyle, marker in (
                    ("stationary_exact", "Exact theory", "-", None),
                    ("stationary_filter_test", "Known filter · test score", "none", "o"),
                    ("frequency_fit_test", "Frequency model · test score", "none", "x")):
                values = [float(rows[name, str(k), source][metric]) for k in (1, 2, 3)]
                ax.plot([1, 2, 3], values, color=color, label=series, linestyle=linestyle,
                        marker=marker, markerfacecolor="white", linewidth=1.45, markersize=6)
            style(ax, percent=row == 0)
            ax.set(xticks=[1, 2, 3], xlim=(0.8, 3.2), ylim=(0.66, 0.92) if row == 0 else (0.32, 1.11))
            if row == 0:
                ax.set_title(f"Scheme {name}")
            else:
                ax.set_xlabel("Past categories used")
            if col == 0:
                ax.set_ylabel("Next-category accuracy" if row == 0 else "Cross-entropy (nats)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.83, bottom=0.18, hspace=0.21, wspace=0.33)
    save(out, "02_history_prediction", fig)


def missing_steps(root, out):
    fig, axes = plt.subplots(2, 2, figsize=(10.9, 6.5))
    label(fig, "Frozen-policy decisions at missing steps",
          "The means give all 15 missing conditions equal weight. Error bars are sample SD of three paired fits.")
    for i, env in enumerate(scheme_de.ENVIRONMENTS):
        table = indexed(root / env / "overall.csv", ("observation", "method"))
        for j, observation in enumerate(study.OBSERVATIONS):
            ax = axes[i, j]
            compare_points(ax, lambda method: table[observation, method], "missing_reward")
            ax.set_title(f"{env} · {OBS_LABEL[observation]}", fontsize=10.5)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.83, bottom=0.11, wspace=0.43, hspace=0.55)
    save(out, "03_missing_step_accuracy", fig)


def switch_and_burst(root, out):
    fig, axes = plt.subplots(2, 2, figsize=(10.9, 6.5))
    label(fig, "Where complete-missing decisions break down",
          "Switch panels exclude episode starts. Eight-step bursts average the three missing rates.")
    for i, env in enumerate(scheme_de.ENVIRONMENTS):
        overall = indexed(root / env / "overall.csv", ("observation", "method"))
        lengths = indexed(root / env / "lengths.csv", ("observation", "mode", "block", "method"))
        compare_points(axes[i, 0], lambda method: overall["complete", method], "missing_switch_reward")
        compare_points(axes[i, 1], lambda method: lengths["complete", "burst", "8", method], "missing_reward")
        axes[i, 0].set_title(f"{env} · missing category switches", fontsize=10.5)
        axes[i, 1].set_title(f"{env} · eight-step missing bursts", fontsize=10.5)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.83, bottom=0.11, wspace=0.43, hspace=0.55)
    save(out, "04_switch_and_burst8", fig)


def paired_changes(root, out):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2), sharey=True)
    label(fig, "Paired improvement over the last observed frame",
          "Complete missingness. Small marks are the three seed differences. Large marks show the mean.")
    limits = []
    for i, env in enumerate(scheme_de.ENVIRONMENTS):
        overall = indexed(root / env / "overall_by_seed.csv", ("observation", "seed", "method"))
        lengths = indexed(root / env / "lengths_by_seed.csv", ("observation", "mode", "block", "seed", "method"))
        for j, method in enumerate(("gru", "task_gru")):
            ax = axes[i, j]
            values = []
            for seed in map(str, study.run.SEEDS):
                a = overall["complete", seed, method]
                b = overall["complete", seed, "locf"]
                c = lengths["complete", "burst", "8", seed, method]
                d = lengths["complete", "burst", "8", seed, "locf"]
                values.append([100 * (float(a[m]) - float(b[m])) for m in ("missing_reward", "missing_switch_reward")]
                              + [100 * (float(c["missing_reward"]) - float(d["missing_reward"]))])
            points = np.array(values)
            limits.extend([points.min(), points.max()])
            title, color, _ = PALETTE[method]
            ax.axhline(0, linewidth=0.85, linestyle="--", color="#667281")
            xs = np.arange(points.shape[1])
            for offset, scores in zip((-0.14, 0, 0.14), points, strict=True):
                ax.scatter(xs + offset, scores, color=color, alpha=0.57, s=27)
            ax.scatter(xs, points.mean(axis=0), color=color, marker="D", edgecolors="white", s=70, zorder=4)
            ax.set(title=f"{env} · {title}", xticks=xs, xticklabels=["All missing", "At switches", "Burst length 8"])
            if j == 0:
                ax.set_ylabel("Difference (percentage points)")
            style(ax)
    axes[0, 0].set_ylim(min(limits) - 3, max(limits) + 3)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.83, bottom=0.11, wspace=0.19, hspace=0.47)
    save(out, "05_paired_vs_last_frame", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dynamics_dir", type=Path)
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    flow_patterns(args.dynamics_dir, args.output)
    history_predictions(args.dynamics_dir, args.output)
    for plot in (missing_steps, switch_and_burst, paired_changes):
        plot(args.experiment_dir, args.output)
    for name in scheme_de.ENVIRONMENTS:
        target = args.output / name
        target.mkdir(exist_ok=True)
        training(args.experiment_dir / name, target)


if __name__ == "__main__":
    main()
