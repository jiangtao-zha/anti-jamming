"""Render the paired office-ticket residual GRU results from retained tables."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

from scripts.chapter4 import gru_adaptation as study
from scripts.chapter4 import gru_adaptation_metrics as metrics
from scripts.chapter4.plot import INK, label, plt, read, save, style


ARM_LABEL = {"partial": "Category visible", "complete": "Category hidden"}
COLOR = {"partial": "#25658f", "complete": "#b35c28"}
METHOD_LABEL = {"full": "Full observation", "zero": "Zero fill", "locf": "Last valid frame",
                "gru": "Original GRU", "task_gru": "Task-aware GRU", "residual_gru": "Residual GRU",
                "posterior_mean": "Posterior mean", "posterior_map": "MAP prototype"}
COMPENSATORS = study.METHODS[1:]


def optional_sd(row, key):
    return float(row[key]) if row[key] else 0


def accuracy(ax, rows):
    data = {(r["observation"], r["method"]): r for r in rows}
    y = np.arange(len(study.METHODS))
    for offset, arm in zip((-0.13, 0.13), study.ARMS, strict=True):
        stats = [data[arm, method] for method in study.METHODS]
        ax.errorbar([float(r["missing_reward_mean"]) for r in stats], y + offset,
                    xerr=[optional_sd(r, "missing_reward_sd") for r in stats],
                    fmt="o", ms=4, capsize=2, color=COLOR[arm], label=ARM_LABEL[arm])
    ax.set(title="Missing-step accuracy", xlabel="Correct routing", xlim=(0, 1.055),
           yticks=y, yticklabels=[METHOD_LABEL[m] for m in study.METHODS], ylim=(len(y) - 0.5, -0.5))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    style(ax)


def paired_accuracy(ax, rows):
    ax.axvline(0, color="#677989", ls=":", lw=1)
    refs = COMPENSATORS[:-1]
    y = np.arange(len(refs))
    for offset, arm in zip((-0.15, 0.15), study.ARMS, strict=True):
        for i, method in enumerate(refs):
            deltas = [100 * float(r["missing_reward_delta"]) for r in rows
                      if r["method"] == "residual_gru" and r["reference"] == method and r["observation"] == arm]
            ax.scatter(deltas, i + offset + np.linspace(-0.09, 0.09, len(deltas)), s=14,
                       color=COLOR[arm], alpha=0.65, zorder=3)
            ax.scatter(np.mean(deltas), i + offset, s=41, linewidth=1,
                       facecolors="none", edgecolors=COLOR[arm], zorder=4)
    ax.set(title="Residual GRU versus imputation controls", xlabel="Missing accuracy change (percentage points)",
           yticks=y, yticklabels=[METHOD_LABEL[m] for m in refs], ylim=(len(y) - 0.5, -0.5))
    style(ax)


def accuracy_by_transition(ax, records):
    levels = ("first", "stay", "switch")
    cases = defaultdict(dict)
    for r in records:
        if (r["group"] == "transition" and r["steps"] != "0"
                and r["method"] in ("gru", "residual_gru")):
            key = tuple(r[k] for k in ("observation", "level", "seed", "scenario"))
            cases[key][r["method"]] = float(r["accuracy"])
    seed_deltas = defaultdict(list)
    for (arm, level, seed, _), scores in cases.items():
        seed_deltas[arm, level, seed].append(100 * (scores["residual_gru"] - scores["gru"]))
    for offset, arm in zip((-0.16, 0.16), study.ARMS, strict=True):
        for i, level in enumerate(levels):
            values = np.array([np.mean(ds) for (a, l, _), ds in seed_deltas.items() if (a, l) == (arm, level)])
            if values.size:
                sd = values.std(ddof=1) if values.size > 1 else 0
                ax.errorbar(i + offset, values.mean(), yerr=sd, capsize=3, fmt="o", ms=4, color=COLOR[arm])
    ax.axhline(0, color="#677989", ls=":", lw=1)
    ax.set(title="Residual versus original by transition", ylabel="Missing accuracy change (pp)",
           xticks=range(len(levels)), xticklabels=("First step", "Same category", "Switch"))
    style(ax)


def diagnostics_by_age(ax, records):
    ages = ("1", "2", "3", "4", "5+", "no_history")
    labels = ("1", "2", "3", "4", "5+", "No history")
    groups = defaultdict(list)
    for r in records:
        if (r["observation"] == "complete" and r["group"] == "history_age"
                and r["last_category_relation"] == "all" and int(r["steps"]) > 0):
            groups[r["method"], r["level"]].append(r)
    for method, color, marker in (("residual_gru", "#25658f", "o"), ("posterior_mean", "#21756a", "s"),
                                  ("posterior_map", "#a26319", "^")):
        rates = []
        for age in ages:
            subset = groups[method, age]
            hits = sum(int(r["correct_count"]) for r in subset)
            denom = sum(int(r["steps"]) for r in subset)
            rates.append(hits / denom if denom else np.nan)
        ax.plot(rates, color=color, marker=marker, markersize=4, label=METHOD_LABEL[method])
    theory = []
    for age in ages:
        subset = groups["posterior_map", age]
        numerator = sum(int(r["steps"]) * float(r["theoretical_map_probability"]) for r in subset)
        denom = sum(int(r["steps"]) for r in subset)
        theory.append(numerator / denom if denom else np.nan)
    ax.plot(theory, color="#697586", linestyle=":", lw=1.4, label="Theoretical MAP")
    ax.set(title="Age under complete outages", xlabel="Steps since latest visible frame",
           ylabel="Correct routing", ylim=(0, 1.03), xticks=range(len(ages)), xticklabels=labels)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper right", frameon=False, fontsize=7)
    style(ax)


def learning_curve(ax, trace):
    by_seed = defaultdict(list)
    for row in trace:
        by_seed[row["seed"]].append(row)
    colors = ("#25658f", "#21756a", "#a26319")
    for (seed, rows), color in zip(sorted(by_seed.items()), colors):
        epochs = [int(r["epoch"]) for r in rows]
        val = [float(r["validation_mse"]) for r in rows]
        ax.plot(epochs, val, color=color, label=seed, lw=1.3, marker="o" if len(epochs) == 1 else None)
        ax.plot(epochs, [float(r["train_mse"]) for r in rows], color=color, linestyle=":", lw=1.1,
                marker="." if len(epochs) == 1 else None)
        best = int(rows[0]["selected_epoch"])
        ax.scatter(best, val[best - 1], color=color, marker="D", s=18, zorder=3)
    ax.set(title="Residual GRU learning", xlabel="Epoch", ylabel="Feature MSE")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="best", frameon=False, fontsize=7, ncol=2, title="Seed")
    style(ax)


def latency(ax, records):
    lookup = {(r["observation"], r["query"], r["method"]): r for r in records}
    y = np.arange(len(study.METHODS))
    for offset, (arm, query) in zip((-0.24, -0.08, 0.08, 0.24), (
        (arm, query) for arm in study.ARMS for query in ("recent_two_missing", "window_empty")
    ), strict=True):
        rows = [lookup[arm, query, m] for m in study.METHODS]
        median = [float(r["median_us_mean"]) for r in rows]
        p90 = [float(r["p90_us_mean"]) for r in rows]
        ax.hlines(y + offset, median, p90, color=COLOR[arm], lw=1)
        ax.scatter(median, y + offset, s=13, color=COLOR[arm],
                   marker="o" if query == "recent_two_missing" else "s")
    ax.set(title="Single-query CPU overhead", xlabel="Microseconds from prepared query",
           yticks=y, yticklabels=[METHOD_LABEL[m] for m in study.METHODS], ylim=(len(y) - 0.5, -0.5))
    style(ax)


def error_accuracy_figure(out, pairs, flips, sample):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    label(fig, "Feature reconstruction and routing correctness",
          f"{sample} · Residual GRU minus original GRU on shared missing steps")
    relevant = [r for r in pairs if r["method"] == "residual_gru" and r["reference"] == "gru"
                and float(r["rate"]) > 0]
    palette = {"random": "#25658f", "burst": "#b35c28"}
    for i, arm in enumerate(study.ARMS):
        ax = axes[0, i]
        ax.axhline(0, color="#677989", ls=":", lw=1)
        ax.axvline(0, color="#677989", ls=":", lw=1)
        for mode, marker, description in (("random", "o", "Random outages"), ("burst", "s", "Consecutive outages")):
            block = [r for r in relevant if r["mode"] == mode and r["observation"] == arm]
            ax.scatter([float(r["missing_mse_delta"]) for r in block],
                       [100 * float(r["missing_reward_delta"]) for r in block],
                       color=palette[mode], marker=marker, s=20, alpha=0.75, label=description)
        ax.set(title=ARM_LABEL[arm], xlabel="Feature MSE change", ylabel="Missing accuracy change (pp)")
        ax.legend(frameon=False, fontsize=8)
        style(ax)
        counts = np.zeros((len(metrics.ERROR_LEVELS), len(metrics.DECISION_LEVELS)), dtype=int)
        for r in flips:
            if (r["observation"] == arm and r["method"] == "residual_gru" and r["reference"] == "gru"
                    and r["group"] == "coverage" and r["level"] == "missing"):
                counts[metrics.ERROR_LEVELS.index(r["error_change"]),
                       metrics.DECISION_LEVELS.index(r["decision_change"])] += int(r["count"])
        shares = 100 * counts / counts.sum()
        ax = axes[1, i]
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for row, column in np.ndindex(shares.shape):
            share = shares[row, column]
            ax.text(column, row, f"{counts[row, column]:,}\n{share:.2f}%", ha="center", va="center",
                    color="white" if share > 55 else INK, fontsize=10)
        ax.set(title=f"{counts.sum():,} paired missing steps",
               xticks=range(3), xticklabels=("Wrong to correct", "Correct to wrong", "Same correctness"),
               yticks=range(3), yticklabels=("Lower MSE", "Equal MSE", "Higher MSE"))
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.105, top=0.82, wspace=0.38, hspace=0.60)
    fig.text(0.15, 0.038, "Each point is one seed and outage scenario. Tables pool paired missing steps.",
             fontsize=9, color=INK)
    save(out, "office_gru_adaptation_error_diagnostics", fig)


def plot(root, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "axes.titleweight": "bold", "text.color": INK, "pdf.fonttype": 42})
    groups = read(root / "group_metrics.csv")
    trace = read(root / "epochs.csv")
    count = len({r["seed"] for r in trace})
    sample = f"{count} paired seed{'s' if count != 1 else ''}"
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.8))
    label(fig, "Residual GRU for missing office-ticket features",
          f"{sample} · 20 equally weighted outage scenarios for main accuracy comparisons · "
          "Error bars show one sample SD when available")
    accuracy(axes[0, 0], read(root / "summary.csv"))
    paired_accuracy(axes[0, 1], read(root / "paired_by_seed.csv"))
    accuracy_by_transition(axes[0, 2], groups)
    diagnostics_by_age(axes[1, 0], groups)
    learning_curve(axes[1, 1], trace)
    latency(axes[1, 2], read(root / "latency_summary.csv"))
    fig.text(0.1, 0.043,
             "Paired points mark seeds and rings mark means. Age groups pool missing test steps. "
             "Dotted learning curves show training MSE.\n"
             "Latency circles mark two missing frames and squares mark an empty window. Lines extend to P90.",
             fontsize=8.5, color=INK)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.135, top=0.85, wspace=0.65, hspace=0.58)
    save(out, "office_gru_adaptation_overview", fig)
    error_accuracy_figure(out, read(root / "paired_scenarios.csv"), read(root / "error_decision_counts.csv"), sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    options = parser.parse_args()
    plot(options.run_dir, options.output_dir)
