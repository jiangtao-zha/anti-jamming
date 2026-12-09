"""Plot Scheme D reward, decision, training diagnostics, and paired-seed results."""

import argparse
from pathlib import Path

import numpy as np

from scripts import office_scheme_d_hybrid_v6 as study
from scripts.benchmark_ticket_routing import TICKETS
from scripts.chapter4.plot import label, plt, read, save, style


COLORS = {study.CPPO: "#216695", study.STANDARD: "#08775d"}
NAMES = {study.CPPO: "V5 CPPO", study.STANDARD: "Standard PPO"}
SEED_COLORS = ("#216695", "#08775d", "#a66117", "#8d538e", "#536271")
CATEGORIES = ("Expense", "Leave", "Building access", "Contract", "Account")
TICKS = (0, 1000, 2000, 3000, 4000, 5000, 6000)


def series(rows, field, **match):
    items = [r for r in rows if all(r[key] == value for key, value in match.items())]
    seeds = sorted({int(r["seed"]) for r in items})
    time = sorted({int(r["episode"]) for r in items})
    values = {(int(r["seed"]), int(r["episode"])): float(r[field]) if r[field] else np.nan for r in items}
    matrix = np.array([[values[(seed, episode)] for episode in time] for seed in seeds])
    return np.array(time), matrix


def draw_average(ax, rows, field, method, *, name=None, linestyle="-", band=False):
    time, matrix = series(rows, field, method=method)
    good = np.any(np.isfinite(matrix), axis=0)
    time, matrix = time[good], matrix[:, good]
    if not len(time):
        return
    y = np.nanmean(matrix, axis=0)
    ax.plot(time, y, lw=1.55, color=COLORS[method], linestyle=linestyle, label=name or NAMES[method])
    if band:
        spread = matrix.std(axis=0, ddof=1)
        ax.fill_between(time, y - spread, y + spread, color=COLORS[method], alpha=.12)


def time_axes(ax, *, percent=False):
    ax.axvspan(900, 1500, color="#a66117", alpha=.09)
    ax.axvline(3000, lw=.75, color="#748090", linestyle=":")
    ax.set(xticks=TICKS, xlim=(0, 6000))
    style(ax, percent=percent)


def rewards(rows, plots):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.95), sharey=True)
    label(fig, "Scheme D · Training and deterministic evaluation",
          "Five paired seeds. Deterministic scores use one frozen monitoring bank. The highlighted interval is episodes 900–1500.")
    for ax, method in zip(axes, study.METHODS, strict=True):
        draw_average(ax, rows, "sampled_reward", method, name="Sampled training reward", linestyle="--", band=False)
        draw_average(ax, rows, "deterministic_reward", method, name="Deterministic monitoring reward", band=True)
        ax.set(title=NAMES[method], xlabel="Training episodes")
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        time_axes(ax)
    axes[0].set_ylabel("Reward per step")
    fig.subplots_adjust(left=.091, right=.969, top=.77, bottom=.16, wspace=.17)
    save(plots, "01_rewards", fig)


def decisions(rows, phase, plots):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.65))
    label(fig, "Scheme D · Strategy and parameter contributions",
          "The lower-right panel decomposes the change in sampled CPPO reward from the window ending at 900 to that ending at 1500.")
    for ax, key, title, ylabel, percent in (
        (axes[0, 0], "monitor_strategy_accuracy", "Deterministic strategy accuracy", "Correct selections", True),
        (axes[0, 1], "monitor_budget_only_gain", "Parameter gain at the same strategy", "Reward per step", False),
        (axes[1, 0], "monitor_expected_regret_if_correct", "Parameter gap to the theoretical optimum", "Expected reward gap", False),
    ):
        for method in study.METHODS:
            draw_average(ax, rows, key, method)
        ax.set(title=title, ylabel=ylabel, xlabel="Training episodes")
        time_axes(ax, percent=percent)
    axes[0, 0].legend(frameon=False, loc="lower right")
    ax = axes[1, 1]
    cppo = sorted((r for r in phase if r["method"] == study.CPPO), key=lambda r: int(r["seed"]))
    x = np.arange(len(cppo))
    above, below = np.zeros(len(x)), np.zeros(len(x))
    for key, name, color in (
        ("training_greedy_route_default_reward", "Greedy strategy", "#586779"),
        ("training_greedy_budget_only_gain", "Greedy parameter", "#216695"),
        ("training_discrete_exploration", "Strategy sampling", "#08775d"),
        ("training_continuous_exploration", "Parameter sampling", "#a66117"),
    ):
        value = np.array([float(row[f"delta_{key}"]) for row in cppo])
        ax.bar(x, value, bottom=np.where(value >= 0, above, below), color=color, width=.48, label=name)
        above += np.maximum(0, value)
        below += np.minimum(0, value)
    ax.scatter(x, [float(row["delta_sampled_reward"]) for row in cppo], s=20, color="#18253b",
               zorder=5, label="Total change")
    ax.axhline(0, color="#748090", lw=.8)
    ax.set(title="Change on the same training transitions", ylabel="Reward change per step")
    ax.set_xticks(x, [row["seed"] for row in cppo])
    ax.set_xlabel("Initialization seed")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8.0, loc="lower center", ncol=5)
    style(ax)
    fig.subplots_adjust(left=.087, right=.971, top=.83, bottom=.16, hspace=.48, wspace=.30)
    save(plots, "02_decision_components", fig)


def network(rows, states, plots):
    fig, axes = plt.subplots(2, 3, figsize=(14.6, 7.35))
    label(fig, "Scheme D · Optimization and action distributions",
          "Windowed optimizer diagnostics use raw pre-clipping norms. Continuous readings come from the five CPPO state prototypes.")
    for ax, field, title, ylabel in (
        (axes[0, 0], "mean_unclipped_grad", "Global gradient norm", "Pre-clipping norm"),
        (axes[0, 1], "mean_kl", "Within-rollout KL", "KL, old to current"),
        (axes[0, 2], "grad_clip_rate", "Minibatches with clipped gradients", "Fraction clipped"),
    ):
        for method in study.METHODS:
            draw_average(ax, rows, field, method)
        ax.set(title=title, ylabel=ylabel)
        time_axes(ax, percent=field == "grad_clip_rate")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 1].set_yscale("log")
    for ax, field, title, ylabel in (
        (axes[1, 0], "latent_mean", "Continuous head mean", "Latent mean"),
        (axes[1, 1], "latent_variance", "Learned exploration variance", "Latent variance"),
    ):
        for i, category in enumerate(TICKETS):
            t, matrix = series(states, field, method=study.CPPO, category=category)
            ax.plot(t, matrix.mean(axis=0), color=SEED_COLORS[i], lw=1.35, label=CATEGORIES[i])
        ax.set(title=title, ylabel=ylabel, xlabel="Training episodes")
        time_axes(ax)
    axes[1, 0].legend(frameon=False, ncol=2, fontsize=7.25, loc="lower right")
    ax = axes[1, 2]
    for method in study.METHODS:
        t, lo = series(rows, "sampled_budget_p10", method=method)
        _, hi = series(rows, "sampled_budget_p90", method=method)
        ax.fill_between(t[1:], lo[:, 1:].mean(axis=0), hi[:, 1:].mean(axis=0), alpha=.18,
                        facecolor=COLORS[method], label=NAMES[method])
    ax.set(title="Sampled budget spread · P10–P90", ylabel="Reserved minutes", xlabel="Training episodes")
    time_axes(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.subplots_adjust(left=.066, right=.979, top=.83, bottom=.10, wspace=.33, hspace=.43)
    save(plots, "03_network_diagnostics", fig)


def seed_performance(rows, tests, plots):
    fig, (trend, heldout) = plt.subplots(1, 2, figsize=(12.35, 4.85))
    label(fig, "Scheme D · Across-seed stability and extension",
          "The monitoring trajectories are shared throughout training. The fresh test only scores the fixed 3000/6000 endpoints.")
    t, matrix = series(rows, "deterministic_reward", method=study.CPPO)
    for seed, y, color in zip(range(42, 47), matrix, SEED_COLORS, strict=True):
        trend.plot(t, y, lw=1.15, color=color, label=f"Seed {seed}")
    t, control = series(rows, "deterministic_reward", method=study.STANDARD)
    trend.plot(t, control.mean(axis=0), lw=1.65, color="#252a36", linestyle="--", label="Standard PPO mean")
    time_axes(trend)
    trend.set(title="CPPO monitoring by seed", xlabel="Training episodes", ylabel="Reward per step")
    trend.legend(frameon=False, ncol=2, fontsize=7.8, loc="lower right")

    fresh = {(r["method"], int(r["seed"]), int(r["episode"])): float(r["reward"])
             for r in tests if r["test"] == "fresh"}
    for i, (seed, color) in enumerate(zip(range(42, 47), SEED_COLORS, strict=True)):
        dx = .055 * (i - 2)
        y = [fresh[(study.CPPO, seed, e)] for e in (3000, 6000)]
        heldout.plot(np.array([0., 1.]) + dx, y, "-o", color=color, ms=4, lw=1.25)
    standard = [np.mean([fresh[(study.STANDARD, s, e)] for s in range(42, 47)]) for e in (3000, 6000)]
    heldout.plot([0., 1.], standard, "--s", color="#252a36", label="Standard PPO mean")
    heldout.set(title="Fresh test · same seeds at both endpoints", xlabel="Checkpoint episode", ylabel="Reward per step",
                xlim=(-.24, 1.24))
    heldout.set_xticks([0, 1], ["3000", "6000"])
    heldout.legend(frameon=False, fontsize=8.7, loc="lower right")
    style(heldout)
    fig.subplots_adjust(left=.087, right=.966, top=.77, bottom=.17, wspace=.27)
    save(plots, "04_seed_stability", fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    evaluation = run / "evaluation"
    figures = run / "plots"
    figures.mkdir(exist_ok=True)
    curves = read(evaluation / "monitor_curves.csv")
    rewards(curves, figures)
    decisions(curves, read(evaluation / "phase_900_1500.csv"), figures)
    network(curves, read(evaluation / "monitor_states.csv"), figures)
    seed_performance(curves, read(evaluation / "test_metrics.csv"), figures)
