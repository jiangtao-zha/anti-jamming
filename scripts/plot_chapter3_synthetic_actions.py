"""Render the non-operational office fixtures from the audit outputs."""

import argparse
from pathlib import Path

from matplotlib.patches import FancyBboxPatch

from scripts.agent_workflow import read_json
from scripts.chapter4.plot import INK, label, plt, read, save, style


def budgets(audit_dir, out):
    rows = read(audit_dir / "synthetic_budget_scan.csv")
    facts = read_json(audit_dir / "synthetic_checks.json")
    default = facts["fixed_office_defaults"][0]["budget"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True)
    label(fig, "Synthetic office processing budget scan",
          "Illustrative work units with the department held fixed. The dotted line marks the public default.")
    for case, color in (("short request", "#216695"), ("long request", "#08775d")):
        points = [row for row in rows if row["case"] == case]
        sizes = [float(r["budget"]) for r in points]
        for axis, metric in zip(axes, ("consumed", "reward"), strict=True):
            axis.plot(sizes, [float(row[metric]) for row in points], "o-", lw=1.5, ms=3.5,
                      label=case.title(), color=color)
    for ax, title, ylabel in zip(axes, ("Work actually performed", "Shared toy reward"),
                                 ("Consumed work units", "Synthetic reward"), strict=True):
        ax.axvline(default, color="#788696", linestyle=":", lw=1.05)
        ax.set(title=title, xlabel="Processing budget (work units)", ylabel=ylabel, xlim=(0.7, 9.3))
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.80, bottom=0.23, wspace=0.26)
    save(out, "01_synthetic_budget_scan", fig)


def flow(out):
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    label(fig, "Joint actions in the synthetic office fixture",
          "Both action paths use the same toy processor and reward function.")
    fig.subplots_adjust(left=0.07, right=0.93, top=0.80, bottom=0.08)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, text, width, face):
        ax.add_patch(FancyBboxPatch((x - width / 2, y - 0.064), width, 0.128,
                    boxstyle="round,pad=0.01,rounding_size=0.015", edgecolor="#c9d8e4",
                    facecolor=face, linewidth=1))
        ax.text(x, y, text, ha="center", va="center", color=INK, fontsize=9.5, linespacing=1.4)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#637d92", "lw": 1.0})

    box(0.5, 0.885, "Synthetic request category and work requirement", 0.72, "#edf2f7")
    box(0.25, 0.60, "Joint fixture\nRoute and sampled budget", 0.38, "#edf2f7")
    box(0.75, 0.60, "Discrete fixture\nRoute and public fixed budget", 0.38, "#edf2f7")
    box(0.5, 0.325, "Shared synthetic processor\nCompletion and consumed work units", 0.68, "#e0f0e9")
    box(0.5, 0.085, "Shared completion and work-cost reward", 0.68, "#e0f0e9")
    for x in (0.25, 0.75):
        arrow((0.5, 0.81), (x, 0.675))
        arrow((x, 0.525), (0.5, 0.399))
    arrow((0.5, 0.25), (0.5, 0.160))
    save(out, "02_synthetic_joint_action_flow", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    budgets(args.audit_dir, args.output)
    flow(args.output)


if __name__ == "__main__":
    main()
