"""Plot the paired office-ticket observations and objectives from retained result tables."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.ticker import PercentFormatter

from scripts.chapter4.observation_objective import METHODS, OBSERVATIONS
from scripts.chapter4.plot import INK, STYLE, label, plt, read, save, style


METHOD_STYLE = {**STYLE, "gru": ("Original GRU", "#a86a12", "^"),
                "task_gru": ("Task-aware GRU", "#08775d", "o")}
OBSERVATION_LABELS = {"partial": "Signal missing", "complete": "Signal and category missing"}
OBSERVATION_COLORS = {"partial": "#216695", "complete": "#a9632a"}


def observation_accuracy(out, stats):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), sharey=True)
    label(fig, "Decision accuracy with and without the current category",
          "Twenty outage conditions carry equal weight. Error bars show ±1 sample SD across three paired seeds.")
    positions = np.arange(len(METHODS))
    for ax, (metric, title) in zip(axes, (("reward", "All steps"), ("missing_reward", "Missing steps")), strict=True):
        for offset, obs in zip((-0.13, 0.13), OBSERVATIONS, strict=True):
            values = [stats[obs, method] for method in METHODS]
            ax.errorbar([float(r[f"{metric}_mean"]) for r in values], positions + offset,
                        xerr=[float(r[f"{metric}_sd"]) for r in values], color=OBSERVATION_COLORS[obs],
                        fmt="o", linestyle="none", ms=5, capsize=3, label=OBSERVATION_LABELS[obs])
        ax.set(title=title, yticks=positions, yticklabels=[METHOD_STYLE[m][0] for m in METHODS],
               ylim=(len(METHODS) - 0.5, -0.5), xlim=(0, 1.04), xlabel="Correct routing")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.21, top=0.80, wspace=0.12)
    save(out, "01_observation_accuracy", fig)


def plot_curve(ax, trace, observation, field, name, color, linestyle="-"):
    seeds = sorted(trace[observation])
    series = [trace[observation][seed] for seed in seeds]
    for rows in series:
        ax.plot([int(r["epoch"]) for r in rows], [float(r[field]) for r in rows], color=color,
                alpha=0.20, linewidth=0.85, linestyle=linestyle)
    common = min(map(len, series))
    avg = np.array([[float(row[field]) for row in rows[:common]] for rows in series]).mean(axis=0)
    ax.plot(np.arange(1, common + 1), avg, color=color, linewidth=1.8, label=name, linestyle=linestyle)


def loss_curves(out, rows, selected):
    traces = {}
    for row in rows:
        traces.setdefault(row["observation"], {}).setdefault(row["seed"], []).append(row)
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.4))
    label(fig, "Original and task-aware GRU learning curves",
          "Thin lines show seeds. Bold lines average epochs shared by all three seeds.")
    for ax, field, title in ((axes[0, 0], "train_mse", "Training feature MSE"),
                             (axes[0, 1], "validation_mse", "Validation feature MSE")):
        plot_curve(ax, traces, "shared", field, "Original GRU", "#696f7e", "--")
        for obs in OBSERVATIONS:
            plot_curve(ax, traces, obs, field, OBSERVATION_LABELS[obs], OBSERVATION_COLORS[obs])
        ax.set_title(title)
    axes[1, 0].set_title("Validation training objective")
    plot_curve(axes[1, 0], traces, "shared", "validation_loss", "Original MSE only", "#696f7e", "--")
    for obs in OBSERVATIONS:
        plot_curve(axes[1, 0], traces, obs, "validation_loss", OBSERVATION_LABELS[obs], OBSERVATION_COLORS[obs])
    axes[1, 1].set_title("Validation classification loss")
    for obs in OBSERVATIONS:
        color = OBSERVATION_COLORS[obs]
        plot_curve(axes[1, 1], traces, obs, "validation_task_loss", OBSERVATION_LABELS[obs], color)
        original = [row for row in selected if row["method"] == "gru" and row["observation"] == obs]
        axes[1, 1].scatter([int(r["selected_epoch"]) for r in original],
                          [float(r["validation_task_loss"]) for r in original],
                          s=35, facecolors="none", edgecolors=color, linewidth=1.1)
    axes[1, 1].scatter([], [], facecolors="none", edgecolors="#696f7e",
                      label="Original selected checkpoints")
    axes[1, 1].legend(loc="center right", fontsize=8, frameon=False)
    axes[0, 0].set_ylabel("Squared error")
    axes[0, 1].set_ylabel("Squared error")
    axes[1, 0].set_ylabel("Loss (each method's objective)")
    axes[1, 1].set_ylabel("Cross-entropy")
    for ax in axes.ravel():
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("GRU training epoch")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.15, hspace=0.29, wspace=0.24)
    save(out, "02_training_objectives", fig)


def feature_error(out, stats):
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 5.0), sharey=True)
    label(fig, "Reconstruction error at missing steps",
          "All errors are measured against the same frozen CNN features. Error bars show ±1 seed SD.")
    compared = METHODS[1:]
    for obs, ax in zip(OBSERVATIONS, axes, strict=True):
        for i, method in enumerate(compared):
            value = stats[obs, method]
            _, color, _ = METHOD_STYLE[method]
            mean, sd = float(value["missing_mse_mean"]), float(value["missing_mse_sd"])
            ax.bar(i, mean, width=0.62, color=color, yerr=sd, capsize=3)
            ax.text(i, mean + sd + 0.12, f"{mean:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set(title=OBSERVATION_LABELS[obs], xticks=range(len(compared)), ylim=(0, 7.1),
               xticklabels=["Zero", "Last\nframe", "Original\nGRU", "Task-aware\nGRU"])
        style(ax)
    axes[0].set_ylabel("Feature MSE")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.79, bottom=0.20, wspace=0.15)
    save(out, "03_feature_error", fig)


def accuracy_by_rate(out, rows):
    stats = {(r["observation"], float(r["rate"]), r["method"]): r for r in rows}
    rates = sorted({float(r["rate"]) for r in rows})
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.4), sharey="row")
    label(fig, "Accuracy by realized outage rate",
          "Each nonzero rate averages random outages and four lengths of consecutive outages equally.")
    for i, (metric, title) in enumerate((("reward", "All steps"), ("missing_reward", "Missing steps"))):
        for obs, ax in zip(OBSERVATIONS, axes[i], strict=True):
            xs = rates if i == 0 else rates[1:]
            for method in METHODS:
                name, color, marker = METHOD_STYLE[method]
                vals = [float(stats[obs, r, method][f"{metric}_mean"]) for r in xs]
                ax.plot(np.array(xs)*100, vals, marker=marker, color=color, label=name, markersize=3.8,
                        linestyle="--" if method == "full" else "-", linewidth=1.3)
            ax.set(xticks=np.array(xs)*100, ylim=(0, 1.04))
            if i == 0:
                ax.set_title(OBSERVATION_LABELS[obs])
            else:
                ax.set_xlabel("Outage rate (%)")
            style(ax, percent=True)
        axes[i, 0].set_ylabel(title + " · correct routing")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5, loc="lower center", frameon=False)
    fig.subplots_adjust(left=0.105, right=0.97, top=0.84, bottom=0.17, hspace=0.29, wspace=0.17)
    save(out, "04_accuracy_by_outage_rate", fig)


def paired_strip(ax, cases, delta, title, xlabel, scale=100):
    ax.axvline(0, color="#7e8fa4", linestyle=":", linewidth=1.1)
    for i, (_, color, records) in enumerate(cases):
        y = i + np.linspace(-0.12, 0.12, len(records))
        values = [float(r[delta])*scale for r in records]
        ax.scatter(values, y, color=color, s=30, alpha=0.82, zorder=3)
        ax.scatter(np.mean(values), i, facecolors="none", edgecolors=color, s=97, linewidth=1.2, zorder=4)
    ax.set(title=title, xlabel=xlabel, yticks=range(len(cases)), yticklabels=[r[0] for r in cases],
           ylim=(len(cases)-0.5, -0.5))
    style(ax)
    ax.grid(axis="x", color="#e4eaf0", linewidth=0.7)


def overview(out, rows):
    def find(obs, method, ref, comparison="compare_methods"):
        return [row for row in rows if row["observation"] == obs and row["method"] == method
                and row["reference_method"] == ref and row["comparison"] == comparison]

    no_class = [(name, METHOD_STYLE[m][1], find("complete", m, m, "hide_category"))
                for m, name in (("zero", "Zero"), ("locf", "Last frame"), ("gru", "Original GRU"))]
    tasks = [(OBSERVATION_LABELS[o], OBSERVATION_COLORS[o], find(o, "task_gru", "gru")) for o in OBSERVATIONS]
    simple = [(f"{label} vs {short}", OBSERVATION_COLORS[obs], find(obs, "task_gru", ref))
              for obs, label in (("partial", "Partial"), ("complete", "Complete"))
              for ref, short in (("zero", "Zero"), ("locf", "Last frame"))]
    fig, axes = plt.subplots(2, 2, figsize=(12.1, 7.0))
    label(fig, "Observation and objective changes · Paired results",
          "Dots mark seed-level changes. Rings mark the paired mean. Accuracy differences are in percentage points.")
    paired_strip(axes[0, 0], no_class, "missing_reward_delta", "Remove the current category", "Missing-step accuracy change (pp)")
    paired_strip(axes[0, 1], tasks, "missing_reward_delta", "Task-aware GRU versus original", "Missing-step accuracy change (pp)")
    paired_strip(axes[1, 0], tasks, "missing_mse_delta", "Task-aware GRU versus original", "Feature MSE change", scale=1)
    paired_strip(axes[1, 1], simple, "missing_reward_delta", "Task-aware GRU versus simple fills", "Missing-step accuracy change (pp)")
    fig.subplots_adjust(left=0.20, right=0.97, top=0.82, bottom=0.12, wspace=0.69, hspace=0.55)
    save(out, "05_results_overview", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out, root = args.output_dir, args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "axes.titleweight": "bold", "text.color": INK, "pdf.fonttype": 42})
    stats = {(r["observation"], r["method"]): r for r in read(root / "summary.csv")}
    observation_accuracy(out, stats)
    loss_curves(out, read(root / "training.csv"), read(root / "selected_validation.csv"))
    feature_error(out, stats)
    accuracy_by_rate(out, read(root / "rate_summary.csv"))
    overview(out, read(root / "paired_by_seed.csv"))


if __name__ == "__main__":
    main()
