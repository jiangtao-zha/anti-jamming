"""Render five figures from the paired Chapter 4 supplement."""

import argparse
from pathlib import Path

from scripts.chapter4.plot import INK, STYLE, label, plt, read, save, style

from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np

from scripts.chapter4.supplement import BUDGETS, INTERVALS, METHODS, trial_dir


BUDGET = BUDGETS["formal"]
INTERVAL_COLOR = ("#08775d", "#216695", "#a86a12")


def interval_rewards(root, seed, episodes, interval):
    with np.load(trial_dir(root, episodes, interval, seed) / "ppo_steps.npz", allow_pickle=False) as data:
        return data["rewards"].reshape(episodes // 20, 20, -1).mean(axis=(1, 2))


def learning(root, out, seeds):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    label(fig, "Complete-observation CPPO · Training reward",
          "Points show realized reward averaged in 20-episode blocks. Shading shows ±1 seed SD.")
    for episodes, ax in zip(BUDGET, axes, strict=True):
        for interval, color, marker in zip(INTERVALS, INTERVAL_COLOR, ("o", "s", "^"), strict=True):
            curves = np.stack([interval_rewards(root, seed, episodes, interval) for seed in seeds])
            avg = curves.mean(axis=0)
            sd = curves.std(axis=0, ddof=1)
            x = np.arange(20, episodes + 1, 20)
            ax.plot(x, avg, color=color, marker=marker, markevery=1 if episodes == 500 else 2, ms=3,
                    label=f"Update every {interval} steps", linewidth=1.35)
            ax.fill_between(x, np.clip(avg - sd, 0, 1), np.clip(avg + sd, 0, 1), color=color, alpha=0.10)
        if episodes == 1000:
            ax.axvline(500, color="#93a1b0", ls=":", lw=1.15)
        ax.set(title=f"{episodes} training episodes", xlabel="Episode", xlim=(0, episodes + 15), ylim=(0, 1.025))
        style(ax)
    axes[0].set_ylabel("Mean realized reward per step")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.80, bottom=0.25, wspace=0.16)
    save(out, "01_training_reward", fig)


def by_interval(out, stats):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.0), sharex="col", sharey="col")
    label(fig, "Decision correctness by PPO update interval",
          "Points are test means across 20 outage conditions and three paired seeds. Bars show ±1 seed SD.")
    draws = np.arange(len(INTERVALS))
    for row, episodes in enumerate(BUDGET):
        for column, (field, title) in enumerate((("reward", "All steps"), ("missing_reward", "Missing steps"))):
            ax = axes[row, column]
            for index, method in enumerate(METHODS):
                name, color, marker = STYLE[method]
                values = [stats[episodes, interval, method] for interval in INTERVALS]
                ax.errorbar(draws + (index - 2) * 0.10, [float(r[f"{field}_mean"]) for r in values],
                            yerr=[float(r[f"{field}_sd"]) for r in values], color=color, marker=marker,
                            capsize=2, linestyle="none", markersize=5, label=name)
            ax.set(xticks=draws, xticklabels=INTERVALS, ylim=(0, 1.04), xlim=(-0.4, 2.4))
            if row == 0:
                ax.set_title(title)
            if column == 0:
                ax.set_ylabel(f"{episodes} episodes")
            if row == 1:
                ax.set_xlabel("Steps between PPO updates")
            style(ax, percent=True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5, loc="lower center", frameon=False)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.82, bottom=0.17, wspace=0.20, hspace=0.23)
    save(out, "02_accuracy_by_update_interval", fig)


def feature_error(out, stats):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.3), sharex=True)
    label(fig, "Feature reconstruction error on missing steps",
          "Relative MSE divides by the zero-filling error within each seed and condition before averaging.")
    pairs = [(episodes, interval) for episodes in BUDGET for interval in INTERVALS]
    slots = np.arange(len(pairs))
    for ax, (field, title) in zip(axes, (("missing_mse", "Feature MSE"), ("mse_over_zero", "MSE relative to zero fill")), strict=True):
        for i, method in enumerate(METHODS[1:]):
            name, color, _ = STYLE[method]
            rows = [stats[episodes, interval, method] for episodes, interval in pairs]
            ax.bar(slots + (i - 1.5) * 0.17, [float(r[f"{field}_mean"]) for r in rows],
                   yerr=[float(r[f"{field}_sd"]) for r in rows], label=name, color=color, width=0.155, capsize=2)
        ax.set_ylabel(title)
        ax.set_ylim(bottom=0)
        ax.axvline(2.5, color="#a8b4c3", linewidth=0.9, ls=":")
        style(ax)
    axes[1].set_xticks(slots, [f"{episodes} ep\n{interval} steps/update" for episodes, interval in pairs])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(left=0.105, right=0.97, top=0.81, bottom=0.21, hspace=0.13)
    save(out, "03_feature_error", fig)


def by_rate(out, rows):
    stats = {(int(r["episodes"]), int(r["interval"]), float(r["rate"]), r["method"]): r for r in rows}
    rates = [0., 0.1, 0.2, 0.3, 0.5]
    points = np.array(rates) * 100
    fig, axes = plt.subplots(2, 3, figsize=(12.1, 7.2), sharey=True, sharex=True)
    label(fig, "Decision correctness by realized outage rate",
          "Each nonzero point gives equal weight to random outages and four burst lengths.")
    for i, episodes in enumerate(BUDGET):
        for j, interval in enumerate(INTERVALS):
            ax = axes[i, j]
            for method in METHODS:
                name, color, marker = STYLE[method]
                group = [stats[episodes, interval, rate, method] for rate in rates]
                ax.plot(points, [float(r["reward_mean"]) for r in group], color=color, marker=marker, ms=4,
                        linestyle="--" if method == "full" else "-", linewidth=1.35, label=name)
            ax.set(title=f"{episodes} episodes · {interval} steps/update", xticks=points, ylim=(0.0, 1.04))
            style(ax, percent=True)
            if j == 0:
                ax.set_ylabel("Correct on all steps")
            if i == 1:
                ax.set_xlabel("Outage rate (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5, loc="lower center", frameon=False)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.83, bottom=0.17, wspace=0.15, hspace=0.23)
    save(out, "04_accuracy_by_missing_rate", fig)


def overview(out, stats, contrasts):
    def values(method, value):
        return np.array([[float(stats[episodes, interval, method][value]) for interval in INTERVALS]
                         for episodes in BUDGET])

    by_pair = {(r["comparison"], int(r["episodes"]), int(r["interval"]), r["method"], r["reference_method"]): r
               for r in contrasts if r["comparison"] in ("original_600", "compensation")}

    def delta(comparison, method, ref):
        return np.array([[100 * float(by_pair[comparison, e, u, method, ref]["reward_delta_mean"])
                          for u in INTERVALS] for e in BUDGET])

    panels = (
        ("Complete CPPO correctness", 100 * values("full", "reward_mean"), "%"),
        ("Mask-GRU vs original 600 / 8", delta("original_600", "mask_gru", "mask_gru"), "pp"),
        ("Mask-GRU MSE vs zero fill", 100 * values("mask_gru", "mse_over_zero_mean"), "% of zero"),
        ("GRU vs zero fill", delta("compensation", "gru", "zero"), "pp"),
        ("Mask-GRU vs zero fill", delta("compensation", "mask_gru", "zero"), "pp"),
        ("Mask-GRU vs last frame", delta("compensation", "mask_gru", "locf"), "pp"),
    )
    scale = max(1, max(float(np.abs(v).max()) for _, v, unit in panels if unit == "pp"))
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 5.8))
    label(fig, "Chapter 4 supplement · Six paired configurations",
          "Score differences show the change in overall correct routing. Positive values indicate higher accuracy.")
    for ax, (title, arr, unit) in zip(axes.ravel(), panels, strict=True):
        if unit == "pp":
            ax.imshow(arr, cmap="RdBu", norm=TwoSlopeNorm(vmin=-scale, vcenter=0, vmax=scale), aspect="auto")
        else:
            ax.imshow(arr, cmap="Blues", norm=Normalize(vmin=0, vmax=max(100, float(arr.max()))), aspect="auto")
        for y, x in np.ndindex(arr.shape):
            value = arr[y, x]
            words = f"{value:+.2f} pp" if unit == "pp" else f"{value:.1f}%"
            intense = abs(value) > scale * 0.63 if unit == "pp" else value > 68
            ax.text(x, y, words, ha="center", va="center", color="white" if intense else INK,
                    fontsize=10, fontweight="bold")
        ax.set(title=title, xticks=range(3), xticklabels=INTERVALS, yticks=range(2), yticklabels=BUDGET)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Steps between PPO updates")
    for ax in axes[:, 0]:
        ax.set_ylabel("Training episodes")
    fig.subplots_adjust(left=0.095, right=0.975, top=0.78, bottom=0.14, wspace=0.34, hspace=0.57)
    save(out, "05_results_overview", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    root, out = args.run_dir, args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "axes.titleweight": "bold", "text.color": INK, "pdf.fonttype": 42})
    stats = {(int(r["episodes"]), int(r["interval"]), r["method"]): r for r in read(root / "configuration_summary.csv")}
    seeds = sorted({int(r["seed"]) for r in read(root / "configuration_by_seed.csv")})
    learning(root, out, seeds)
    by_interval(out, stats)
    feature_error(out, stats)
    by_rate(out, read(root / "rate_summary.csv"))
    overview(out, stats, read(root / "paired_summary.csv"))


if __name__ == "__main__":
    main()
