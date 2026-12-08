"""Plot the verified comparison between the two fixed learning rates."""

import argparse
from pathlib import Path

import numpy as np

from scripts.agent_workflow import read_json
from scripts.chapter4.plot import label, plt, save, style
from scripts import office_scheme_d_lr as study


LR_COLORS = {study.HIGH: "#216695", study.LOW: "#a45516"}
SEED_COLORS = ("#216695", "#a45516", "#187560")


def curves(root, out, pairs):
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.0), sharex=True, sharey=True)
    label(fig, "Training reward by learning rate and update interval",
          "The lines show 50-episode moving averages. Shading spans the three paired seeds.")
    window = 50
    kernel = np.full(window, 1 / window)
    for i, policy in enumerate(study.reference.MODES):
        for j, interval in enumerate(study.cadence.INTERVALS):
            ax = axes[i, j]
            for rate, directory in ((study.HIGH, study.ARCHIVE), (study.LOW, root)):
                values = []
                for _, seed in pairs:
                    fit = study.cadence.fit_dir(directory, interval, policy, seed)
                    with np.load(fit / "rollout.npz", allow_pickle=False) as archive:
                        values.append(np.convolve(archive["reward"].mean(axis=1), kernel, mode="valid"))
                data = np.stack(values)
                time = np.arange(window, window + data.shape[1])
                color = LR_COLORS[rate]
                ax.fill_between(time, data.min(axis=0), data.max(axis=0), color=color, alpha=0.12)
                ax.plot(time, data.mean(axis=0), color=color, label=f"LR {rate:.4f}", linewidth=1.5)
            ax.axvline(2000, color="#828b97", linestyle="--", linewidth=0.8)
            ax.set(title=f"{policy} · {interval} steps", xlim=(0, 3000), ylim=(0, 1.03))
            style(ax, percent=True)
            if i == 1:
                ax.set_xlabel("Training episodes")
            if j == 0:
                ax.set_ylabel("Sampled reward rate")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.095, right=0.97, top=0.82, bottom=0.16, hspace=0.37, wspace=0.20)
    save(out, "01_learning_curves", fig)


def heatmap(out, summary):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.55), sharey=True)
    label(fig, "Joint performance after 3,000 episodes",
          "Cell color shows mean holdout accuracy. Labels include seed SD, minimum and complete five-class coverage.")
    finals = {(r["policy"], r["learning_rate"], r["interval"]): r for r in summary["checkpoints"] if r["episode"] == 3000}
    for ax, policy in zip(axes, study.reference.MODES, strict=True):
        grid = [[finals[policy, rate, interval] for interval in study.cadence.INTERVALS] for rate in study.RATES]
        mean = np.array([[r["overall"]["mean"] for r in row] for row in grid])
        field = ax.imshow(mean, cmap="YlGn", vmin=0, vmax=1, aspect="auto")
        for i, j in np.ndindex(mean.shape):
            r = grid[i][j]
            text_color = "white" if mean[i, j] >= 0.64 else "#1c3041"
            ax.text(j, i - 0.25, f"{100*r['overall']['mean']:.2f}%", ha="center", va="center",
                    color=text_color, fontsize=14, fontweight="bold")
            ax.text(j, i - 0.045, f"SD {100*r['overall']['sd']:.2f} pp", ha="center", va="center", color=text_color, fontsize=9)
            ax.text(j, i + 0.13, f"Min {100*r['minimum_seed_accuracy']:.2f}%",
                    ha="center", va="center", color=text_color, fontsize=8.8)
            ax.text(j, i + 0.30, f"{r['perfect_seeds']}/3 all five",
                    ha="center", va="center", color=text_color, fontsize=8.8)
        ax.set(title=policy, xlabel="PPO update interval")
        ax.set_xticks(range(len(study.cadence.INTERVALS)), labels=[str(x) + " steps" for x in study.cadence.INTERVALS])
        ax.set_yticks(range(len(study.RATES)), labels=[f"{r:.4f}" for r in study.RATES])
        ax.set_xticks(np.arange(-0.5, len(study.cadence.INTERVALS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(study.RATES), 1), minor=True)
        ax.spines[:].set_visible(False)
        ax.grid(which="minor", color="white", linewidth=1.4)
        ax.tick_params(axis="both", which="both", length=0)
    axes[0].set_ylabel("Learning rate")
    scale = fig.add_axes([0.92, 0.24, 0.016, 0.51])
    bar = fig.colorbar(field, cax=scale, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0%", "50%", "100%"])
    bar.outline.set_visible(False)
    fig.subplots_adjust(left=0.12, right=0.895, top=0.80, bottom=0.20, wspace=0.17)
    save(out, "02_joint_accuracy_heatmap", fig)


def paired_seeds(out, rows, pairs):
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.7), sharey=True)
    label(fig, "Paired seed accuracy after 3,000 episodes",
          "Each line connects the same initialization and trajectory seed on the same test set.")
    selected = {(r["policy"], r["interval"], r["learning_rate"], r["init_seed"]): r["overall"]
                for r in rows if r["episode"] == 3000}
    for i, policy in enumerate(study.reference.MODES):
        for j, interval in enumerate(study.cadence.INTERVALS):
            ax = axes[i, j]
            for ((seed, _), color, shift) in zip(pairs, SEED_COLORS, (-0.055, 0, 0.055), strict=True):
                acc = [selected[policy, interval, rate, seed] for rate in study.RATES]
                ax.plot(np.arange(2) + shift, acc, color=color, marker="o", markersize=5.5, linewidth=1.45,
                        label=f"Seed {seed}")
            ax.set(title=f"{policy} · {interval} steps", ylim=(0, 1.06), xlim=(-0.19, 1.19))
            ax.set_xticks([0, 1], labels=[f"{r:.4f}" for r in study.RATES])
            if i == 1:
                ax.set_xlabel("Learning rate")
            if j == 0:
                ax.set_ylabel("Holdout accuracy")
            style(ax, percent=True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.095, right=0.97, top=0.82, bottom=0.17, hspace=0.44, wspace=0.22)
    save(out, "03_paired_seed_accuracy", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = read_json(args.run_dir / "metadata.json")["train_pairs"]
    curves(args.run_dir, args.output, pairs)
    heatmap(args.output, read_json(args.run_dir / "summary.json"))
    paired_seeds(args.output, study.typed_rows(args.run_dir / "milestone_scores.csv"), pairs)


if __name__ == "__main__":
    main()
