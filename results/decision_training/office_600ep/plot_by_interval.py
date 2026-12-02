"""Compare both policy modes within each update interval using the existing runs."""

from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter, StrMethodFormatter
import numpy as np

from plot_and_check import OUT, WINDOW, load_runs, series, words


MODELS = {
    "CPPO": ("#176391", "-", "o"),
    "Standard PPO": ("#AE5B28", (0, (5, 2.35)), "s"),
}
INTERVALS = (8, 16, 32)


def chart(data, filename, *, accuracy):
    if accuracy:
        title = words("CPPO 与 Standard PPO 的切换首步命中率", "CPPO vs Standard PPO after category changes")
        caption = words("工单马尔可夫任务 · 固定留出集 · 点为更新后的评测均值 · 阴影为 3 个种子的取值范围",
                        "Office-ticket Markov task · Fixed holdout · Markers follow updates · Shading shows the three-run range")
        ylabel = words("切换首步命中率", "First-step accuracy")
    else:
        title = words("CPPO 与 Standard PPO 的训练实得奖励", "Observed rewards for CPPO and Standard PPO")
        caption = words("工单马尔可夫任务 · 每个点为连续 160 步、3 个种子的实得奖励均值",
                        "Office-ticket Markov task · Each marker averages 160 observed rewards across three runs")
        ylabel = words("每步平均实得奖励", "Mean observed reward per step")

    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11.85, 4.7))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.085, right=0.965, bottom=0.155, top=0.705, wspace=0.16)
    fig.text(0.085, 0.941, title, fontsize=19, weight="bold", color="#16242F")
    fig.text(0.085, 0.862, caption, fontsize=10.3, color="#4F5D67")
    for ax, interval in zip(axes, INTERVALS, strict=True):
        ax.set_title(words(f"每 {interval} 步更新", f"Update every {interval} steps"),
                     loc="left", color="#253948", fontsize=11.4, pad=8)
        ax.set_xlim(0, 9600)
        ax.set_ylim(-0.025, 1.035)
        ax.xaxis.set_major_locator(MultipleLocator(3200))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        if accuracy:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y", color="#DEE6EA", linewidth=0.78)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#929FA8")
        ax.spines["left"].set_color("#929FA8")
        ax.tick_params(axis="both", colors="#35434E", labelsize=9.15, length=3, width=0.8, pad=5)
        for model, (color, line, marker) in MODELS.items():
            raw, checkpoints, hit, _ = data[(model, interval)]
            if accuracy:
                x = checkpoints
                y = hit.mean(axis=1)
                ax.fill_between(x, hit.min(axis=1), hit.max(axis=1), color=color, alpha=0.10, linewidth=0)
            else:
                x = np.arange(WINDOW, raw.shape[1] + 1, WINDOW)
                y = raw.reshape(3, -1, WINDOW).mean(axis=(0, 2))
            ax.plot(x, y, color=color, linestyle=line, linewidth=1.85, marker=marker,
                    markersize=3.4 if accuracy else 2.8, markeredgewidth=0, clip_on=False, label=model, zorder=3)
    axes[0].set_ylabel(ylabel, fontsize=10.3, labelpad=8)
    fig.supxlabel(words("训练交互步数", "Training interactions"), fontsize=10.3, y=0.047)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center left",
               bbox_to_anchor=(0.077, 0.795), frameon=False, ncol=2, fontsize=10.5, columnspacing=1.6)
    fig.savefig(OUT / filename, dpi=195, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    raw, checkpoints, final = load_runs()
    grouped = {(m, k): series(raw, checkpoints, final, m, k) for k in INTERVALS for m in MODELS}
    chart(grouped, "ticket-cppo-600ep-rewards-by-update-interval.png", accuracy=False)
    chart(grouped, "ticket-cppo-600ep-hit-rate-by-update-interval.png", accuracy=True)
    for interval in INTERVALS:
        cp, sm = (grouped[(name, interval)] for name in MODELS)
        delta, hit = cp[0].mean(axis=1) - sm[0].mean(axis=1), cp[2][-1] - sm[2][-1]
        print(interval, "CPPO minus Standard, reward", np.round(delta, 6).tolist(),
              "switch-hit percentage points", np.round(100 * hit, 4).tolist(),
              "means", round(float(delta.mean()), 6), round(float(100 * hit.mean()), 4))
