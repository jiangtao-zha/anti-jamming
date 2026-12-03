"""Plot archived Chapter 4 office-ticket evidence as PNG and vector PDF."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import PercentFormatter
import numpy as np


MAIN = ("full", "zero", "locf", "gru", "mask_gru")
WINDOWS = ("mask_gru_w2", "mask_gru", "mask_gru_w8")
ABLATE = ("gru", "mask_only", "gap_only", "mask_gru")
STYLE = {
    "full": ("Complete CPPO", "#28344d", "X"),
    "zero": ("Zero", "#8b6260", "v"),
    "locf": ("LOCF", "#216695", "s"),
    "gru": ("GRU", "#a86a12", "^"),
    "mask_gru": ("Mask-GRU", "#08775d", "o"),
    "mask_only": ("Mask only", "#9b4e83", "D"),
    "gap_only": ("Gap only", "#657c30", "P"),
    "mask_gru_w2": ("Window 2", "#8c55a0", "s"),
    "mask_gru_w8": ("Window 8", "#257b9f", "^"),
}
INK, RULE = "#18253b", "#dfe6ed"


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def label(fig, title, note=None):
    fig.suptitle(title, x=0.07, y=0.98, ha="left", fontsize=16, fontweight="bold", color=INK)
    if note:
        fig.text(0.07, 0.924, note, color="#4e5e74", fontsize=9, va="top")


def style(ax, percent=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RULE)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, linewidth=0.7)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))


def save(out, name, fig):
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{name}.{suffix}", dpi=210, facecolor="white")
    plt.close(fig)


def architecture(out):
    fig, ax = plt.subplots(figsize=(11, 5.3))
    label(fig, "Chapter 4 · Causal feature compensation", "The synthetic ticket category stays available at every decision.")
    fig.subplots_adjust(top=0.86, left=0.07, right=0.94, bottom=0.09)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, w, h, words, color="#e9f1f8"):
        ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                                   facecolor=color, edgecolor="none"))
        ax.text(x, y, words, ha="center", va="center", fontsize=10.5, color=INK, linespacing=1.45)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="-|>", color="#4e657b", lw=1.45, shrinkA=0, shrinkB=0))

    box(0.13, 0.57, 0.22, 0.16, "Ticket environment\nMarkov class sequence")
    box(0.39, 0.57, 0.20, 0.16, "Feature availability\nPaired outage mask")
    box(0.65, 0.77, 0.23, 0.16, "Observed\nFrozen CNN feature")
    box(0.65, 0.37, 0.23, 0.19, "Missing\nPast features, mask, gap\n→ one-way GRU", "#e1f2e9")
    box(0.65, 0.12, 0.23, 0.12, "Known current class")
    box(0.90, 0.57, 0.17, 0.16, "Frozen actor\nDepartment choice")
    arrow((0.25, 0.57), (0.28, 0.57))
    arrow((0.50, 0.62), (0.53, 0.73))
    arrow((0.50, 0.52), (0.53, 0.42))
    arrow((0.77, 0.73), (0.82, 0.63))
    arrow((0.77, 0.42), (0.82, 0.52))
    arrow((0.77, 0.12), (0.90, 0.47))
    ax.text(0.02, 0.92, "TRAINING", color="#4e5e74", fontweight="bold", fontsize=9)
    ax.text(0.165, 0.92, "Complete features supervise the GRU on masked frames.", color=INK, fontsize=10)
    save(out, "01_architecture", fig)


def masks(out, root):
    first = sorted(root.glob("seed-*/trajectories_and_masks.npz"))[0]
    with np.load(first, allow_pickle=False) as bank:
        ids = bank["scenario_ids"].tolist()
        keys = ("random_30_0", "burst_30_1", "burst_30_2", "burst_30_4", "burst_30_8")
        arrays = np.stack([bank["test_mask"][ids.index(k), :4].ravel() for k in keys])
    fig, ax = plt.subplots(figsize=(11, 3.9))
    label(fig, "Random and consecutive outages", "First four held-out episodes from the same bank; coverage is 30% over the full bank.")
    ax.imshow(arrays, cmap=ListedColormap(["#e5edf6", "#236d83"]), aspect="auto",
              interpolation="none", vmin=0, vmax=1)
    ax.set_yticks(range(len(arrays)), ["Random", "Burst · 1", "Burst · 2", "Burst · 4", "Burst · 8"])
    ax.set_xticks([7.5, 23.5, 39.5, 55.5], ["Episode 1", "Episode 2", "Episode 3", "Episode 4"])
    for cut in (15.5, 31.5, 47.5):
        ax.axvline(cut, color="white", lw=2)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.legend(handles=[Patch(color="#e5edf6", label="Observed"), Patch(color="#236d83", label="Missing")],
              loc="upper left", bbox_to_anchor=(0, -0.17), frameon=False, ncol=2)
    fig.subplots_adjust(left=0.17, right=0.96, top=0.78, bottom=0.26)
    save(out, "02_outage_masks", fig)


def training(out, rows):
    epochs = sorted({int(r["epoch"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11.1, 4.8), sharey=True)
    label(fig, "Feature compensation learning curves", "Points are seed means. Shading spans ±1 sample standard deviation.")
    for ax, field, title in zip(axes, ("train_mse", "validation_mse"), ("Training", "Validation"), strict=True):
        for method in ("gru", "mask_gru"):
            by_epoch = np.array([[float(r[field]) for r in rows if r["method"] == method and int(r["epoch"]) == e]
                                 for e in epochs])
            mid, spread = by_epoch.mean(axis=1), by_epoch.std(axis=1, ddof=1)
            name, color, marker = STYLE[method]
            ax.plot(epochs, mid, marker=marker, ms=4, color=color, label=name)
            ax.fill_between(epochs, mid - spread, mid + spread, color=color, alpha=0.12)
        ax.set(title=title, xlabel="Supervised epoch", xticks=epochs)
        style(ax)
    axes[0].set_ylabel("Feature MSE")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="lower center", frameon=False)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.81, bottom=0.24, wspace=0.18)
    save(out, "03_training_validation_loss", fig)


def lines(ax, summary, keys, xs, methods, metric, rename=None):
    low = 1.0
    for method in methods:
        points = [summary[k, method] for k in keys]
        y = np.array([float(p[f"{metric}_mean"]) for p in points])
        sd = np.array([float(p[f"{metric}_sd"]) for p in points])
        name, color, marker = STYLE[method]
        if rename and method in rename:
            name = rename[method]
        ax.errorbar(xs, y, yerr=sd, label=name, color=color, marker=marker, markersize=4,
                    linewidth=1.3, capsize=2, linestyle="--" if method == "full" else "-")
        low = min(low, float((y - sd).min()))
    style(ax, percent=True)
    floor = max(0, min(0.95, np.floor(low * 20) / 20 - 0.02))
    ax.set_ylim(floor, 1.025)
    return floor


def performance_by_rate(out, summary):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.3))
    label(fig, "Decision performance by outage rate", "Greedy decisions across three seeds. Bars show ±1 sample standard deviation.")
    rates = [0, 10, 20, 30, 50]
    for c, (mode, block, title) in enumerate((("random", 0, "Random"), ("burst", 4, "4-step bursts"))):
        keys = [f"{mode}_{p:02d}_{block}" for p in rates[1:]]
        lines(axes[0, c], summary, ["complete_00_0", *keys], rates, MAIN, "reward")
        lines(axes[1, c], summary, keys, rates[1:], MAIN, "missing_reward")
        axes[0, c].set(title=title, xticks=rates)
        axes[1, c].set(xlabel="Realized missing rate (%)", xticks=rates[1:])
    for row in axes:
        floor = min(ax.get_ylim()[0] for ax in row)
        for ax in row:
            ax.set_ylim(floor, 1.025)
    axes[0, 0].set_ylabel("Correct on all steps")
    axes[1, 0].set_ylabel("Correct on missing steps")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5, loc="lower center", frameon=False)
    fig.subplots_adjust(left=0.092, right=0.96, top=0.84, bottom=0.16, wspace=0.20, hspace=0.30)
    save(out, "04_performance_by_rate", fig)


def performance_by_length(out, summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    label(fig, "Consecutive outage length and history window", "All banks have 50% missing observations. Error bars are seed standard deviations.")
    lengths = [1, 2, 4, 8]
    keys = [f"burst_50_{n}" for n in lengths]
    left_floor = lines(axes[0], summary, keys, lengths, MAIN, "missing_reward")
    right_floor = lines(axes[1], summary, keys, lengths, WINDOWS, "missing_reward", {"mask_gru": "Window 4"})
    axes[0].set_ylim(min(left_floor, right_floor), 1.025)
    axes[0].set(title="Method comparison", ylabel="Correct on missing steps")
    axes[1].set_title("Mask-GRU window")
    for ax in axes:
        ax.set(xlabel="Exact burst length (steps)", xticks=lengths)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False, fontsize=8, ncol=3)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.78, bottom=0.31, wspace=0.14)
    save(out, "05_bursts_and_history", fig)


def reconstruction_tradeoff(out, rows):
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    label(fig, "Feature reconstruction and decision loss", "One point per method, outage condition and seed. Correctness is compared on paired missing steps.")
    lookup = {(r["seed"], r["scenario"], r["method"]): r for r in rows if float(r["rate"])}
    for method in MAIN[1:]:
        name, color, marker = STYLE[method]
        cases = [r for r in lookup.values() if r["method"] == method]
        x = [float(r["missing_mse"]) for r in cases]
        y = [100 * (float(lookup[r["seed"], r["scenario"], "full"]["missing_reward"]) - float(r["missing_reward"]))
             for r in cases]
        ax.scatter(x, y, s=38, alpha=0.57, color=color, label=name, marker=marker)
    ax.set(xlabel="Missing-step feature MSE", ylabel="Missing-step correctness loss (pp)")
    style(ax)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="lower center", ncol=4)
    fig.subplots_adjust(left=0.13, right=0.96, top=0.81, bottom=0.22)
    save(out, "06_feature_error_vs_reward", fig)


def ablation(out, summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1))
    label(fig, "Ablation of mask and elapsed time", "Window 4, shared seed and parameter budget. Bars show ±1 seed standard deviation.")
    keys = ["random_30_0", "burst_30_4", "burst_50_8"]
    xs = np.arange(len(keys))
    for ax, metric, title in zip(axes, ("missing_mse", "missing_reward"), ("Feature MSE", "Correct on missing steps"), strict=True):
        for i, method in enumerate(ABLATE):
            name, color, _ = STYLE[method]
            stats = [summary[key, method] for key in keys]
            ax.bar(xs + (i - 1.5) * 0.175, [float(row[f"{metric}_mean"]) for row in stats], width=0.16, color=color,
                   yerr=[float(row[f"{metric}_sd"]) for row in stats], capsize=2, label=name)
        ax.set(xticks=xs, xticklabels=["Random 30%", "4-step 30%", "8-step 50%"], title=title)
        style(ax, percent=metric == "missing_reward")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="lower center", frameon=False)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.80, bottom=0.20, wspace=0.22)
    save(out, "07_mask_gap_ablation", fig)


def overview(out, metrics, speed):
    seeds = sorted({r["seed"] for r in metrics})
    actual = [r for r in metrics if float(r["rate"])]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    label(fig, "Office-ticket benchmark · Experiment overview",
          "All 20 outage scenarios carry equal weight. Dots mark individual seeds. Rings mark seed means.")
    panels = (
        (axes[0, 0], actual, "reward", "Correct on all steps", MAIN, True),
        (axes[0, 1], actual, "missing_reward", "Correct on missing steps", MAIN, True),
        (axes[1, 0], actual, "missing_mse", "Missing-step feature MSE", MAIN[1:], False),
        (axes[1, 1], speed, "latency_median_us", "Single prepared frame · CPU µs", MAIN, False),
    )
    for ax, source, field, title, methods, percent in panels:
        low = np.inf
        for i, m in enumerate(methods):
            values = [np.mean([float(r[field]) for r in source if r["seed"] == seed and r["method"] == m])
                      for seed in seeds]
            _, color, marker = STYLE[m]
            low = min(low, min(values))
            ax.scatter(values, i + np.linspace(-0.12, 0.12, len(values)), s=37, alpha=0.86, color=color, marker=marker)
            ax.scatter(np.mean(values), i, s=125, facecolor="none", edgecolor=color, linewidth=1.25)
        ax.set(title=title, yticks=range(len(methods)), yticklabels=[STYLE[m][0] for m in methods],
               ylim=(len(methods) - 0.5, -0.5))
        style(ax)
        ax.grid(axis="x", color=RULE, linewidth=0.7)
        if percent:
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.set_xlim(max(0, min(0.90, low - 0.035)), 1.015)
    fig.subplots_adjust(left=0.15, right=0.96, top=0.84, bottom=0.08, wspace=0.41, hspace=0.47)
    save(out, "08_results_overview", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run, out = args.run_dir, args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "text.color": INK, "pdf.fonttype": 42, "axes.titleweight": "bold",
                         "figure.facecolor": "white", "legend.fontsize": 9})
    stats = {(r["scenario"], r["method"]): r for r in read(run / "summary.csv")}
    actual = read(run / "metrics_by_seed.csv")
    architecture(out)
    masks(out, run)
    training(out, read(run / "training.csv"))
    performance_by_rate(out, stats)
    performance_by_length(out, stats)
    reconstruction_tradeoff(out, actual)
    ablation(out, stats)
    overview(out, actual, read(run / "inference.csv"))


if __name__ == "__main__":
    main()
