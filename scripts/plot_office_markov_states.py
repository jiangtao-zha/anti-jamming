"""Render the ticket sequences and state distributions from sealed office evidence."""

import argparse
from pathlib import Path
import platform
import shlex
import sys

import numpy as np

from scripts.agent_workflow import digest, read_json, write_json


FLOW_NAMES = {"symmetric": "Symmetric", "directed": "Directed", "capped_age": "Capped age"}
FLOW_COLORS = ("#2D6696", "#AD5D23", "#23866E")
TICKET_COLORS = ("#7291CA", "#FAA260", "#50B8A0", "#B677B9", "#F0D064")


def load_tracks(source, manifest, flow, seed):
    relative = f"tracks/{flow}--holdout-{seed}.npz"
    path = source / relative
    if digest(path) != manifest["files"][relative]:
        raise ValueError(f"Holdout track hash changed for {relative}")
    with np.load(path, allow_pickle=False) as saved:
        return saved["category"].copy()


def draw_trajectories(output, stage, sample_seed, sequences, labels):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    fig, axes = plt.subplots(3, 1, figsize=(9.2, 5.8), layout="constrained", sharex=True)
    color_map = ListedColormap(TICKET_COLORS)
    boundaries = np.arange(len(labels) + 1) - 0.5
    color_norm = BoundaryNorm(boundaries, color_map.N)
    for flow, axis in zip(FLOW_NAMES, axes, strict=True):
        track = sequences[flow]
        heatmap = axis.imshow(track, aspect="auto", norm=color_norm, cmap=color_map, interpolation="nearest")
        axis.set(title=FLOW_NAMES[flow], yticks=np.arange(len(track)),
                 yticklabels=[str(e) for e in range(1, len(track) + 1)])
        axis.set_xticks(np.arange(track.shape[1]), np.arange(1, track.shape[1] + 1))
        axis.set_xticks(np.arange(-0.5, track.shape[1], 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(track), 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=1)
        axis.tick_params(which="both", length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[-1].set_xlabel("Position in episode")
    fig.supylabel("Episode")
    colorbar = fig.colorbar(heatmap, ax=axes, ticks=np.arange(len(labels)), aspect=28, pad=0.03)
    colorbar.ax.set_yticklabels(labels)
    colorbar.outline.set_visible(False)
    fig.suptitle(f"Office ticket sequences · {stage} held-out seed {sample_seed}")
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def draw_distributions(output, stage, statistics, transitions, labels):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    category_ticks = np.arange(len(labels))
    age_ticks = np.arange(3)
    width = 0.22
    for i, (flow, color) in enumerate(zip(FLOW_NAMES, FLOW_COLORS, strict=True)):
        segment = [r for r in statistics if r["flow"] == flow and r["partition"] == "holdout"]
        counts = np.sum([r["category_count"] for r in segment], axis=0)
        risk = np.sum([r["at_risk_by_position_and_age"] for r in segment], axis=(0, 1))
        switches = np.sum([r["switch_by_position_and_age"] for r in segment], axis=(0, 1))
        shift = (i - 1) * width
        axes[0].bar(category_ticks + shift, counts / counts.sum(), width=width, color=color,
                    label=FLOW_NAMES[flow])
        switch_rate = np.divide(switches, risk, out=np.full(3, np.nan), where=risk > 0)
        axes[1].bar(age_ticks + shift, switch_rate, width=width, color=color)
        bars = axes[2].bar(age_ticks + shift, risk, width=width, color=color)
        axes[2].bar_label(bars, labels=[str(n) for n in risk], label_type="center", color="white", fontsize=8)
    symmetric = np.asarray(transitions["flows"]["symmetric"]["stationary"])
    axes[0].plot(category_ticks, symmetric, linestyle=(0, (3, 3)), color="#424854", linewidth=1.5,
                 label="Uniform theoretical share")
    ages = transitions["age_hazard"]
    first_order = 1 - transitions["flows"]["symmetric"]["matrix"][0][0]
    axes[1].plot(age_ticks, [first_order] * 3, linestyle=(0, (3, 3)), color="#424854", linewidth=1.4,
                 label="Symmetric and directed theory")
    axes[1].scatter(age_ticks + width, ages, marker="D", facecolors="white", edgecolors="#244B39", zorder=3,
                    label="Capped age theory")
    axes[0].set(title="Ticket mix", ylabel="Share of held-out tickets", xticks=category_ticks,
                xticklabels=["building\naccess" if name == "building access" else name for name in labels])
    axes[1].set(title="Observed probability of switching", ylabel="Share of eligible steps",
                xlabel="Capped current age", xticks=age_ticks, xticklabels=("1", "2", "3+"))
    axes[2].set(title="Eligible steps by age", ylabel="Held-out steps with a next ticket",
                xlabel="Capped current age", xticks=age_ticks, xticklabels=("1", "2", "3+"))
    axes[0].set_ylim(0, 0.29)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[2].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[2].margins(y=0.16)
    for axis in axes:
        axis.grid(axis="y", color="#e2e7eb", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    axes[1].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle(f"Office ticket distributions · {stage} held-out data")
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def render(source, output):
    import matplotlib
    matplotlib.use("Agg")

    if output.is_relative_to(source) or (output.exists() and any(output.iterdir())):
        raise ValueError("Choose an empty output directory separate from the sealed experiment")
    manifest_path = source / "manifest.json"
    manifest = read_json(manifest_path)
    for relative in ("metadata.json", "track_statistics.json", "transitions.json"):
        if digest(source / relative) != manifest["files"][relative]:
            raise ValueError(f"Evidence hash changed for {relative}")
    meta = read_json(source / "metadata.json")
    seed = meta["heldout_seeds"][0]
    samples = {flow: load_tracks(source, manifest, flow, seed)[:4] for flow in FLOW_NAMES}
    statistics = read_json(source / "track_statistics.json")
    transitions = read_json(source / "transitions.json")
    output.mkdir(parents=True, exist_ok=True)
    figures = ("state-trajectories.png", "state-distribution-and-age.png")
    draw_trajectories(output / figures[0], meta["stage"], seed, samples, meta["tickets"])
    draw_distributions(output / figures[1], meta["stage"], statistics, transitions, meta["tickets"])
    write_json(output / "manifest.json", {
        "task_id": meta["task_id"], "run_id": meta["run_id"], "stage": meta["stage"],
        "source_manifest_sha256": digest(manifest_path), "script_sha256": digest(Path(__file__)),
        "command": shlex.join([sys.executable, "-B", "-m", "scripts.plot_office_markov_states", *sys.argv[1:]]),
        "versions": {"python": platform.python_version(), "matplotlib": matplotlib.__version__},
        "selected_holdout_seed": seed, "selected_episodes": [1, 2, 3, 4],
        "files": {name: digest(output / name) for name in figures},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        render(args.input_dir.resolve(), args.output_dir.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
