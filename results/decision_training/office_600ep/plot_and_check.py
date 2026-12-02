"""Verify matched training budgets and plot the two project PPO policy modes."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np


BASE = Path(__file__).parent
OUT = BASE / "results"
PAIRS = [BASE / f"pair-{i}" for i in range(3)]
MODELS = {"CPPO": "signal_and_jammer", "Standard PPO": "jammer_only"}
STYLE = {
    8: ("#147861", "-", "o"),
    16: ("#3168A2", (0, (5, 2)), "s"),
    32: ("#AB6225", (0, (5, 2, 1, 2)), "^"),
}
WINDOW = 160


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


available_fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ("Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei")
             if f in available_fonts), None)
if font:
    plt.rcParams["font.family"] = [font, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def words(zh, en):
    return zh if font else en


def load_runs():
    config = [json.loads((path / "config.json").read_text()) for path in PAIRS]
    raw = []
    checkpoints = []
    final = []
    for path in PAIRS:
        with np.load(path / "actual-rewards.npz", allow_pickle=False) as file:
            raw.append({name: file[name] for name in file.files})
        checkpoints.extend(read(path / "checkpoints.csv"))
        final.extend(read(path / "final.csv"))
    assert len(final) == 18 and len({(p["initialization_seed"], p["path_seed"]) for p in config}) == 3
    assert set(r["adam_updates"] for r in final) == {"3600"}
    assert all(c["implementation"] == "rl_framework.ppo_agent.PPOAgent" and c["steps"] == 9600 for c in config)
    for records in raw:
        assert len(records) == 6
        for mode in MODELS.values():
            jobs = [records[f"{mode}-{interval}"] for interval in STYLE]
            assert all(len(run) == 9600 and set(run) == {0, 1} for run in jobs)
            assert all(np.array_equal(run[:8], jobs[0][:8]) for run in jobs)
    return raw, checkpoints, final


def series(raw, checkpoints, final, model, interval):
    mode = MODELS[model]
    rewards = np.stack([group[f"{mode}-{interval}"] for group in raw])
    group = [r for r in checkpoints if r["model"] == model and int(r["update_interval"]) == interval]
    ends = sorted({int(r["steps"]) for r in group})
    assert ends[0] == 0 and ends[-1] == 9600 and all(step % interval == 0 for step in ends)
    scores = []
    for step in ends:
        rows = sorted([r for r in group if int(r["steps"]) == step], key=lambda r: r["initialization_seed"])
        assert len(rows) == 3 and all(int(r["ppo_updates"]) == step // interval for r in rows)
        scores.append([float(r["switch_hit"]) for r in rows])
    terminal = sorted((r for r in final if r["model"] == model and int(r["update_interval"]) == interval),
                      key=lambda r: r["initialization_seed"])
    assert len(terminal) == 3 and all(int(r["truncated_rollouts"]) == (600 if interval == 8 else 0)
                                     for r in terminal)
    np.testing.assert_allclose(rewards.mean(axis=1), [float(r["rollout_mean_reward"]) for r in terminal])
    np.testing.assert_allclose(scores[-1], [float(r["switch_hit"]) for r in terminal])
    return rewards, np.array(ends), np.array(scores), terminal


def start_plot(title, caption, ylabel, percent):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.65), sharey=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.092, right=0.971, bottom=0.152, top=0.695, wspace=0.158)
    fig.text(0.092, 0.93, title, fontsize=19, fontweight="bold", color="#16242F")
    fig.text(0.092, 0.852, caption, fontsize=10.4, color="#4F5D67")
    for ax, model in zip(axes, MODELS, strict=True):
        ax.set_title(model, loc="left", color="#243645", fontsize=11.6, pad=7)
        ax.set_xlim(0, 9600)
        ax.set_ylim(-0.03, 1.035)
        ax.xaxis.set_major_locator(MultipleLocator(2400))
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DBE5EA", linewidth=0.8)
        ax.spines[["right", "top"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#909DA7")
        ax.tick_params(colors="#35434E", labelsize=9.2, length=3, width=0.7, pad=4)
        ax.set_xlabel(words("训练交互步数", "Training interactions"), fontsize=10, labelpad=6)
    axes[0].set_ylabel(ylabel, fontsize=10.2, labelpad=7)
    return fig, axes


def write_chart(fig, axes, name):
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center left",
               bbox_to_anchor=(0.083, 0.777), frameon=False, ncol=3, fontsize=10.25, columnspacing=1.5)
    fig.savefig(OUT / name, dpi=195, facecolor="white")
    plt.close(fig)


def reward_chart(data):
    fig, axes = start_plot(
        words("600 回合训练的实得奖励", "Observed rewards over 600 episodes"),
        words("工单马尔可夫任务 · 每个点为连续 160 步实际奖励的均值 · 每组 3 个种子",
              "Office-ticket Markov task · Each point averages 160 logged rewards per run · Three runs per group"),
        words("平均实得奖励", "Mean observed reward"), percent=False,
    )
    for ax, model in zip(axes, MODELS, strict=True):
        for interval, (color, line, marker) in STYLE.items():
            raw, _, _, _ = data[(model, interval)]
            blocks = raw.reshape(3, -1, WINDOW).mean(axis=2)
            steps = np.arange(WINDOW, 9601, WINDOW)
            ax.plot(steps, blocks.mean(axis=0), color=color, linestyle=line, marker=marker, markersize=2.8,
                    linewidth=1.7, label=words(f"每 {interval} 步更新", f"Update every {interval} steps"))
    write_chart(fig, axes, "ticket-cppo-600ep-actual-rewards.png")


def accuracy_chart(data):
    fig, axes = start_plot(
        words("600 回合切换首步命中率", "First-step accuracy after switches"),
        words("工单马尔可夫任务 · 同一留出集的 863 个切换首步 · 阴影为三个种子的最小至最大值",
              "Office-ticket Markov task · Same 863 holdout switches · Bands show the three-run range"),
        words("切换首步命中率", "First-step accuracy"), percent=True,
    )
    for ax, model in zip(axes, MODELS, strict=True):
        for interval, (color, line, marker) in STYLE.items():
            _, ends, scores, _ = data[(model, interval)]
            ax.fill_between(ends, scores.min(axis=1), scores.max(axis=1), color=color, alpha=0.095, linewidth=0)
            ax.plot(ends, scores.mean(axis=1), color=color, linestyle=line, marker=marker, markersize=3.6,
                    linewidth=1.8, clip_on=False,
                    label=words(f"每 {interval} 步更新", f"Update every {interval} steps"))
    write_chart(fig, axes, "ticket-cppo-600ep-switch-hit-rate.png")


def write_summary(data):
    rows = []
    for (model, interval), (rewards, steps, accuracy, runs) in data.items():
        rows.append({
            "model": model, "update_interval": interval, "runs": len(runs), "episodes": 600, "interactions": 9600,
            "ppo_updates": int(runs[0]["ppo_updates"]), "adam_updates": int(runs[0]["adam_updates"]),
            "actual_reward_mean": float(rewards.mean()), "last_1600_actual_reward_mean": float(rewards[:, -1600:].mean()),
            "final_switch_hit_mean": float(accuracy[-1].mean()), "final_switch_hit_min": float(accuracy[-1].min()),
            "final_switch_hit_max": float(accuracy[-1].max()),
            "final_expected_sample_reward_mean": float(np.mean([float(r["expected_sample_reward"]) for r in runs])),
        })
        print(model, interval, rows[-1]["actual_reward_mean"], rows[-1]["final_switch_hit_mean"])
    with (OUT / "ticket-cppo-600ep-summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir()
    raw, checkpoints, final = load_runs()
    data = {(model, interval): series(raw, checkpoints, final, model, interval)
            for model in MODELS for interval in STYLE}
    write_summary(data)
    reward_chart(data)
    accuracy_chart(data)
