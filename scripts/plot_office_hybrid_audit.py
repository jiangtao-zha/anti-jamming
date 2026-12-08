"""Plot the office action-path evidence without running training."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch

from scripts.agent_workflow import read_json
from scripts.benchmark_ticket_routing import DESKS, TICKETS
from scripts.chapter4.plot import INK, label, plt, read, save, style


def parameter_scan(out, rows, audit):
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9), gridspec_kw={"width_ratios": [1.2, 1]})
    label(fig, "Scheme D office reward under attempted parameter changes",
          f"{audit['holdout_episodes']} held-out episodes · {audit['normalized_values_scanned']} candidate values · "
          f"maximum reward change {audit['largest_reward_change_with_offered_parameter']:.3g}")
    ax = axes[0]
    for office_choice, name, color in (
            ("correct_department", "Route to the correct department", "#08775d"),
            ("wrong_department", "Route to a wrong department", "#a45516")):
        points = [r for r in rows if r["metric_group"] == "whole_holdout" and r["department"] == office_choice]
        ax.plot([float(r["proposed_normalized_parameter"]) for r in points], [float(r["mean_reward"]) for r in points],
                color=color, marker="o", lw=1.5, ms=3.3, label=name)
    ax.set(xlabel="Offered normalized value (the scorer receives only the department)", ylabel="Mean binary reward",
           xlim=(-0.025, 1.025), ylim=(-0.13, 1.13), title="Fixed departments")
    ax.set_yticks([0, 0.5, 1])
    ax.legend(frameon=False, loc="center")
    style(ax)

    measures = {(r["ticket"], r["department"]): float(r["mean_reward"]) for r in rows
                if r["metric_group"] == "ticket_department" and float(r["proposed_normalized_parameter"]) == 0.5}
    grid = np.array([[measures[ticket, desk] for desk in DESKS] for ticket in TICKETS])
    ax = axes[1]
    ax.imshow(grid, cmap=ListedColormap(["#eff3f6", "#c1e5d9"]), vmin=0, vmax=1, aspect="auto")
    for i, j in np.ndindex(grid.shape):
        ax.text(j, i, str(int(grid[i, j])), ha="center", va="center", color=INK,
                fontsize=10, fontweight="bold" if grid[i, j] else "normal")
    ax.set(title="Reward matrix stays constant", xticks=range(len(DESKS)),
           xticklabels=[d.title() if d != "IT" else d for d in DESKS],
           yticks=range(len(TICKETS)), yticklabels=[t.title() for t in TICKETS],
           xlabel="Routed department")
    ax.set_xticks(np.arange(-0.5, len(DESKS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(TICKETS), 1), minor=True)
    ax.tick_params(axis="both", which="both", length=0)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.19, wspace=0.48)
    save(out, "01_parameter_effect_scan", fig)


def network(out, audit):
    fig, ax = plt.subplots(figsize=(11.3, 6.3))
    label(fig, "Current office policy inputs and outputs",
          "Both archived policies use a categorical department choice. The normalized scalar was tested separately.")
    fig.subplots_adjust(left=0.05, right=0.96, top=0.82, bottom=0.06)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, text, width=0.38, height=0.103, face="#edf2f7", outline="#d6e1ea", line="-"):
        ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                    boxstyle="round,pad=0.008,rounding_size=0.011", facecolor=face,
                                    edgecolor=outline, linestyle=line, linewidth=1.08))
        ax.text(x, y, text, ha="center", va="center", color=INK, fontsize=9.4, linespacing=1.42)

    def arrow(x, top, bottom):
        ax.annotate("", xy=(x, bottom), xytext=(x, top),
                    arrowprops={"arrowstyle": "->", "color": "#648092", "linewidth": 1.0})

    for x, policy in zip((0.262, 0.738), ("CPPO", "Standard PPO"), strict=True):
        info = audit["architecture"][policy]
        ax.text(x, 0.967, policy, ha="center", va="center", color=INK, fontsize=13, fontweight="bold")
        category = f"Category one-hot ({info['category_dimensions']})"
        if policy == "CPPO":
            features = f"CNN prototype embedding ({info['embedding_dimensions']}) + category\nEncoder output: {info['encoded_dimensions']}"
            box(x, 0.846, "Synthetic prototype (2 × 64) + " + category)
        else:
            features = f"Category MLP\nEncoder output: {info['encoded_dimensions']}"
            box(x, 0.846, category)
        box(x, 0.667, features)
        hidden = " → ".join(map(str, info["shared_actor_hidden"]))
        box(x, 0.498, f"Actor trunk ({hidden})\nCritic separately reads the encoder")
        box(x, 0.330, f"Categorical: {info['discrete_logits']} departments\nContinuous dimension: {info['continuous_dimensions']}",
            face="#e0f0ea", outline="#bcdcd0")
        for start, end in ((0.792, 0.725), (0.614, 0.556), (0.444, 0.389)):
            arrow(x, start, end)
        arrow(x, 0.275, 0.22)

    box(0.5, 0.156, "Shared office scoring · correct department → 1, wrong department → 0",
        width=0.86, height=0.095, face="#e0f0ea", outline="#bcdcd0")
    box(0.5, 0.05, "Isolated diagnostic: one normalized scalar · no office execution route",
        width=0.77, height=0.066, face="#fff5e8", outline="#c98d55", line="--")
    save(out, "02_office_policy_architecture", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = read_json(args.audit_dir / "audit.json")
    parameter_scan(args.output, read(args.audit_dir / "parameter_scan.csv"), report)
    network(args.output, report)


if __name__ == "__main__":
    main()
