"""Plot the Scheme C evaluation tables without rerunning any fits."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.ticker import PercentFormatter

from scripts.chapter4 import scheme_c as study
from scripts.chapter4.plot import STYLE, label, plt, read, save, style


PALETTE = {**STYLE, "task_gru": ("Task-aware GRU", "#08775d", "o"),
           "markov": ("Markov", "#77539c", "D")}
OBS_LABEL = {"partial": "Partial · category visible", "complete": "Complete · category missing"}
OBS_COLOR = {"shared": "#a86a12", "partial": "#216695", "complete": "#08775d"}


def indexed(path, keys):
    return {tuple(row[key] for key in keys): row for row in read(path)}


def series(ax, rows, group, field, title, selected=False):
    path = {}
    for row in rows:
        if row["observation"] == group and row[field]:
            path.setdefault(row["seed"], []).append(row)
    if not path:
        return
    color = OBS_COLOR[group]
    values = [[float(row[field]) for row in fit] for fit in path.values()]
    for fit in values:
        ax.plot(np.arange(1, len(fit) + 1), fit, color=color, alpha=0.23, linewidth=0.9)
    common = min(map(len, values))
    ax.plot(np.arange(1, common + 1), np.mean([fit[:common] for fit in values], axis=0),
            color=color, linewidth=1.7, label=title)
    if selected:
        for fit in path.values():
            endpoint = int(fit[0]["selected_epoch"])
            ax.scatter(endpoint, float(fit[endpoint - 1][field]), s=28, facecolors="white",
                       edgecolors=color, linewidths=1.0, zorder=5)


def training(root, out):
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.1))
    label(fig, "Training and validation loss",
          "Thin curves show fits. Bold curves average shared epochs. Circles mark selected checkpoints.")
    rows = read(root / "training.csv")
    for index, (field, title, logscale) in enumerate((
            ("train_mse", "Training feature MSE", True), ("validation_mse", "Validation feature MSE", True),
            ("train_task_loss", "Training classification loss", False),
            ("validation_task_loss", "Validation classification loss", False))):
        ax = axes.ravel()[index]
        for group, name in (("shared", "Ordinary GRU"), ("partial", "Task-aware · partial"),
                            ("complete", "Task-aware · complete")):
            series(ax, rows, group, field, name, selected=index in (1, 3))
        ax.set(title=title, xlabel="Epoch", ylabel="Loss")
        if logscale:
            ax.set_yscale("log")
        style(ax)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.17, top=0.84, hspace=0.46, wspace=0.29)
    save(out, "01_training_curves", fig)


def compare_points(ax, record, metric, offset=0.0, filled=True):
    for i, method in enumerate(study.METHODS):
        _, color, marker = PALETTE[method]
        row = record(method)
        ax.errorbar(float(row[f"{metric}_mean"]), i + offset,
                    xerr=float(row[f"{metric}_sd"] or 0), fmt=marker, color=color,
                    markerfacecolor=color if filled else "white", ms=5.5, capsize=2.3, linewidth=1.2)
    ax.set(yticks=range(len(study.METHODS)),
           yticklabels=[PALETTE[m][0] for m in study.METHODS],
           ylim=(len(study.METHODS) - 0.55, -0.45), xlim=(0, 1.08), xticks=np.linspace(0, 1, 6), xlabel="Correct routing")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    style(ax)


def accuracy(root, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8))
    label(fig, "Decision accuracy with missing observations",
          "Equal weight over 15 outage conditions. Error bars are sample SD across three paired fits.")
    stats = indexed(root / "overall.csv", ("observation", "method"))
    for i, observation in enumerate(study.OBSERVATIONS):
        for j, (metric, name) in enumerate((("reward", "all steps"), ("missing_reward", "missing steps"))):
            ax = axes[i, j]
            compare_points(ax, lambda method: stats[observation, method], metric)
            ax.set_title(f"{OBS_LABEL[observation]} · {name}", fontsize=10.5)
    fig.subplots_adjust(left=0.17, right=0.96, top=0.84, bottom=0.11, wspace=0.44, hspace=0.53)
    save(out, "02_method_accuracy", fig)


def conditions(root, out):
    fig, axes = plt.subplots(2, 2, figsize=(10.9, 7.1), sharey=True)
    label(fig, "Missing-step accuracy by rate and outage length",
          "Rate panels average the five mechanisms. Mechanism panels average 10%, 30% and 50%.")
    by_rate = indexed(root / "rates.csv", ("observation", "rate", "method"))
    by_length = indexed(root / "lengths.csv", ("observation", "mode", "block", "method"))
    cases = (("random", "0"), ("burst", "1"), ("burst", "2"), ("burst", "4"), ("burst", "8"))
    for i, observation in enumerate(study.OBSERVATIONS):
        for method in study.METHODS:
            name, color, marker = PALETTE[method]
            rate_scores = [float(by_rate[observation, str(rate), method]["missing_reward_mean"])
                           for rate in study.RATES]
            length_scores = [float(by_length[observation, mode, block, method]["missing_reward_mean"])
                             for mode, block in cases]
            options = {"label": name, "color": color, "marker": marker, "ms": 4.5, "lw": 1.3}
            axes[i, 0].plot([10, 30, 50], rate_scores, **options)
            axes[i, 1].plot(range(len(cases)), length_scores, **options)
        axes[i, 0].set(title=OBS_LABEL[observation], xticks=[10, 30, 50], xticklabels=["10%", "30%", "50%"],
                       ylabel="Correct routing", xlabel="Missing rate")
        axes[i, 1].set(title=OBS_LABEL[observation], xticks=range(len(cases)),
                       xticklabels=["Random", "1", "2", "4", "8"], xlabel="Burst length (steps)")
        for ax in axes[i]:
            ax.set_ylim(0, 1.04)
            style(ax, percent=True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.20, top=0.84, hspace=0.57, wspace=0.19)
    save(out, "03_rate_and_burst", fig)


def switching(root, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    label(fig, "Decision accuracy at missing category switches",
          "Episode starts are excluded. Dots show category changes. Hollow marks show category stays.")
    stats = indexed(root / "overall.csv", ("observation", "method"))
    for observation, ax in zip(study.OBSERVATIONS, axes, strict=True):
        record = lambda method: stats[observation, method]
        compare_points(ax, record, "missing_switch_reward", offset=-0.14)
        compare_points(ax, record, "missing_stay_reward", offset=0.14, filled=False)
        ax.set_title(OBS_LABEL[observation])
    fig.subplots_adjust(left=0.17, right=0.96, bottom=0.16, top=0.78, wspace=0.46)
    save(out, "04_switch_accuracy", fig)


def reconstruction(root, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.9), sharex=True, sharey=True)
    label(fig, "Feature reconstruction and decision accuracy",
          "Each mark is one outage condition for one fit. Larger marks show method means.")
    rows = read(root / "metrics_by_seed.csv")
    for observation, ax in zip(study.OBSERVATIONS, axes, strict=True):
        for method in study.METHODS[1:]:
            name, color, marker = PALETTE[method]
            xy = np.array([(float(r["missing_mse"]), float(r["missing_reward"])) for r in rows
                           if r["observation"] == observation and r["method"] == method and r["missing_mse"]])
            ax.scatter(*xy.T, c=color, marker=marker, alpha=0.28, s=17)
            ax.scatter(*xy.mean(axis=0), c=color, marker=marker, edgecolors="white", linewidth=0.6,
                       s=73, label=name)
        style(ax, percent=True)
        ax.set(title=OBS_LABEL[observation], xlabel="Missing-step feature MSE", ylim=(0, 1.04))
    axes[0].set_ylabel("Missing-step correct routing")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.25, top=0.79, wspace=0.17)
    save(out, "05_feature_error_vs_accuracy", fig)


def duration(root, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True)
    label(fig, "Use of category duration cues",
          "Same latest category and gap. A negative shift means that a longer run reduces predicted persistence.")
    rows = read(root / "duration_probe.csv")
    for observation, ax in zip(study.OBSERVATIONS, axes, strict=True):
        for method in ("gru", "task_gru", "markov"):
            name, color, marker = PALETTE[method]
            gaps = (1, 2, 4)
            means = []
            for gap in gaps:
                age_groups = [[float(r["persistence_projection"]) for r in rows
                               if (r["observation"], r["method"], int(r["gap"]), int(r["age"])) ==
                               (observation, method, gap, age)] for age in (1, 3)]
                means.append(np.mean(age_groups[1]) - np.mean(age_groups[0]))
            ax.plot(gaps, means, color=color, marker=marker, ms=5, lw=1.4, label=name)
        ax.axhline(0, color="#778294", linestyle="--", linewidth=0.8)
        ax.set(title=OBS_LABEL[observation], xticks=[1, 2, 4], xlabel="Steps since latest observation")
        style(ax)
    axes[0].set_ylabel("Long-run minus short-run projection")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.23, top=0.78, wspace=0.19)
    save(out, "06_duration_probe", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for plot in (training, accuracy, conditions, switching, reconstruction, duration):
        plot(args.run_dir, args.output_dir)


if __name__ == "__main__":
    main()
