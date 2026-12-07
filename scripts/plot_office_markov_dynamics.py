"""Plot prediction, routing, and training results on separate axes."""

import csv

import numpy as np


FLOW_NAMES = {"symmetric": "Symmetric", "directed": "Directed", "capped_age": "Capped age"}
POLICIES = ("CPPO", "Standard PPO", "Current category", "One-ticket delay")
COLORS = ("#245885", "#a45516", "#187560", "#7a587c")


def plot_evidence(destination, stage, routes, predictions, analytical):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ticks = np.arange(len(FLOW_NAMES))
    labels = list(FLOW_NAMES.values())

    def style(axis):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e1e5eb", linewidth=0.8)
        axis.set_axisbelow(True)

    def save(fig, filename):
        fig.savefig(destination / filename, dpi=160, facecolor="white")
        plt.close(fig)

    def point_range(axis, x, samples, color, label):
        mean = float(np.mean(samples))
        axis.plot([x, x], [min(samples), max(samples)], color=color, alpha=0.65, linewidth=2)
        axis.scatter(x, mean, color=color, label=label, s=36, zorder=3)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), layout="constrained")
    for metric, axis, title, unit in zip(
        ("log_loss", "brier"), axes, ("Log-loss gain from history", "Brier-score gain from history"),
        ("Mean difference (nats)", "Mean difference"), strict=True,
    ):
        for i, flow in enumerate(FLOW_NAMES):
            for j, method in enumerate(("exact", "frequency")):
                a, b = f"q0_{metric}", f"qH_{metric}"
                scores = [r[a] - r[b] for r in predictions if r["flow"] == flow and r["method"] == method]
                point_range(axis, i + j * 0.19, scores, COLORS[j],
                            ("Known parameters", "Estimated frequencies")[j] if i == 0 else None)
            theory = analytical[flow]["mean"][a] - analytical[flow]["mean"][b]
            axis.scatter(i - 0.19, theory, color=COLORS[2], s=35, marker="D",
                         label="Analytical expectation" if i == 0 else None, zorder=3)
        axis.axhline(0, color="#616874", linewidth=0.9)
        axis.set(title=title, ylabel=unit, xticks=ticks, xticklabels=labels)
        style(axis)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Office tickets · {stage} next-category probability scores")
    save(fig, "prediction-probability-scores.png")

    fig, axis = plt.subplots(figsize=(8.2, 4.3), layout="constrained")
    for i, flow in enumerate(FLOW_NAMES):
        for j, (method, field, method_label) in enumerate(
            (("exact", "q0_accuracy", "Known parameters"),
             ("frequency", "q0_accuracy", "Estimated current category + clock"),
             ("frequency", "qH_accuracy", "Estimated current category + clock + history"))
        ):
            samples = [r[field] for r in predictions if r["flow"] == flow and r["method"] == method]
            point_range(axis, i + (j - 1) * 0.16, samples, COLORS[j], method_label if i == 0 else None)
    axis.set(title=f"Next-category top-1 accuracy · {stage}", ylabel="Fraction correct",
             xticks=ticks, xticklabels=labels, ylim=(0, 1.04))
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    style(axis)
    save(fig, "prediction-accuracy.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.5), layout="constrained", sharey=True)
    for axis, field, title in zip(axes, ("greedy_hit", "expected_sample_reward"),
                                  ("Greedy desk selection", "Sampling from the desk distribution"), strict=True):
        for i, flow in enumerate(FLOW_NAMES):
            for j, policy in enumerate(POLICIES):
                scores = [r[field] for r in routes if r["flow"] == flow and r["policy"] == policy
                          and r["phase"] in ("final", "fixed")]
                point_range(axis, i + (j - 1.5) * 0.15, scores, COLORS[j], policy if i == 0 else None)
        axis.set(title=title, xticks=ticks, xticklabels=labels, ylim=(-0.02, 1.04))
        style(axis)
    axes[0].set_ylabel("Fraction routed correctly")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"Held-out office-ticket routing · {stage}")
    save(fig, "routing-hit.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained", sharey=True)
    for flow, axis in zip(FLOW_NAMES, axes, strict=True):
        for policy, color in zip(POLICIES[:2], COLORS[:2], strict=True):
            pattern = f"{flow}--{policy.lower().replace(' ', '-')}--*"
            curves = []
            for folder in sorted((destination.parent / "fits").glob(pattern)):
                if not folder.is_dir():
                    continue
                with (folder / "updates.csv").open(newline="", encoding="utf-8") as handle:
                    reward = np.array([int(r["reward_total"]) / 16 for r in csv.DictReader(handle)])
                window = 4 if stage == "smoke" else 20
                averages = np.convolve(reward, np.ones(window) / window, mode="valid")
                curves.append(averages)
            stacked = np.stack(curves)
            x = np.arange(window, window + len(curves[0]))
            axis.fill_between(x, stacked.min(axis=0), stacked.max(axis=0), color=color, alpha=0.12)
            axis.plot(x, stacked.mean(axis=0), color=color, linewidth=1.6, label=policy)
        axis.set(title=FLOW_NAMES[flow], xlabel="Training episode", ylim=(0, 1.02))
        style(axis)
    axes[0].set_ylabel("Sampled reward per ticket")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Office routing reward during training · {stage}")
    save(fig, "training-reward.png")
