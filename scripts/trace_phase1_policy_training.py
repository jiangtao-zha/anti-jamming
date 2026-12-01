"""Record a matched CPPO and Standard PPO training trace on archived simulation data."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from rl_framework.evaluate_phase1 import Phase1OnlineEvaluator, SOURCE
from scripts.evaluate_pairing_policies import (
    BATCH_SIZE, PPO_EPOCHS, TRAIN_SEEDS, UPDATES, average_metrics,
    chosen_metrics, fit_policy, greedy_actions, load_split,
)
from scripts.validate_receiver_pairings import write_rows


MODELS = (('CPPO', 'signal_and_jammer'), ('Standard PPO', 'jammer_only'))


def fit_with_trace(snapshot, train, policy, mode, seed, trace):
    rewards = train.reward

    def record(round_number, indices, actions):
        trace.append({
            'policy': policy, 'initialization_seed': seed, 'round': round_number,
            'samples': len(indices), 'mean_rollout_reward': float(rewards[indices, actions].mean()),
            'mean_rollout_delta_sinr_db': float(train.metrics['delta_sinr_db'][indices, actions].mean()),
            'rollout_detection_rate': float(train.metrics['detected_after'][indices, actions].mean()),
        })

    agent = fit_policy(snapshot, train, mode, seed, on_rollout=record)
    steps = int(agent.optimizer.state[agent.actor.discrete_head.weight]['step'].item())
    expected = UPDATES * PPO_EPOCHS * ((len(train.signal) + BATCH_SIZE - 1) // BATCH_SIZE)
    if steps != expected:
        raise ValueError(f'{policy} performed {steps} optimizer steps, expected {expected}')
    print(f'{policy} seed {seed}: {UPDATES} recorded rounds, {steps} Adam steps', flush=True)
    return agent, steps


def plot_trace(trace, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rounds = np.arange(1, UPDATES + 1)
    fig, ax = plt.subplots(figsize=(9.6, 5.1))
    fig.subplots_adjust(left=0.116, right=0.945, bottom=0.15, top=0.777)
    fig.text(0.116, 0.936, 'CPPO and Standard PPO training', fontsize=22, weight='bold', color='#1A3047')
    fig.text(0.116, 0.863, 'Archived simulation  ·  672 observations per round  ·  21 shared fixed actions',
             fontsize=10.5, color='#4B6173')
    for (policy, _), color, marker in zip(MODELS, ('#21629E', '#BA6433'), ('o', 's'), strict=True):
        runs = np.array([[row['mean_rollout_reward'] for row in trace
                          if row['policy'] == policy and row['initialization_seed'] == seed]
                         for seed in TRAIN_SEEDS])
        ax.fill_between(rounds, runs.min(axis=0), runs.max(axis=0), color=color, alpha=0.13, linewidth=0)
        ax.plot(rounds, runs.mean(axis=0), color=color, linewidth=2.4, marker=marker, markersize=3.8,
                label=policy)
    ax.set(xlim=(0.75, UPDATES + 0.25), xticks=[1, 4, 8, 12, 16, 20, 24],
           xlabel='Training round', ylabel='Mean sampled reward')
    ax.grid(axis='y', color='#E5EBF0', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    for name in ('left', 'bottom'):
        ax.spines[name].set_color('#BBC8D3')
    ax.tick_params(colors='#4B6173', width=0.8)
    ax.legend(loc='lower right', frameon=False, fontsize=10)
    fig.text(0.116, 0.045, 'Lines show the mean of 3 seeds. Shading shows the min–max range.',
             fontsize=9.4, color='#4B6173')
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', default=SOURCE, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Choose a fresh output directory')

    frozen = json.loads((args.source_dir / 'frozen_choices.json').read_text())
    dev_path = args.source_dir / 'development' / 'metrics.csv'
    if sha256(dev_path.read_bytes()).hexdigest() != frozen['development_sha256']:
        parser.error('Offline development matrix does not match its frozen hash')
    env = Phase1OnlineEvaluator(frozen)
    snapshot = {
        'actions': list(env.actions), 'scenes': env.scenes, 'strengths': tuple(env.configs),
        'development_seeds': frozen['development_seeds'], 'holdout_seeds': frozen['holdout_seeds'],
    }
    if set(snapshot['development_seeds']).intersection(snapshot['holdout_seeds']):
        parser.error('Development and holdout seeds overlap')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    train = load_split(dev_path, snapshot, 'development')
    trace = []
    agents = []
    for policy, mode in MODELS:
        for seed in TRAIN_SEEDS:
            agent, steps = fit_with_trace(snapshot, train, policy, mode, seed, trace)
            agents.append((policy, seed, steps, agent))

    holdout = load_split(args.source_dir / 'holdout' / 'metrics.csv', snapshot, 'holdout')
    final = []
    for policy, seed, steps, agent in agents:
        scores = chosen_metrics(holdout, greedy_actions(agent, holdout))
        final.append({'policy': policy, 'initialization_seed': seed, 'adam_steps': steps,
                      **average_metrics(scores)})
    write_rows(args.output_dir / 'training_trace.csv', trace)
    write_rows(args.output_dir / 'holdout_by_seed.csv', final)
    summary = []
    for policy, _ in MODELS:
        rows = [row for row in final if row['policy'] == policy]
        metrics = ('reward', 'delta_sinr_db', 'detected_after', 'false_peak_count_after')
        summary.append({'policy': policy, **{name: np.mean([row[name] for row in rows]) for name in metrics}})
    write_rows(args.output_dir / 'holdout_summary.csv', summary)
    plot_trace(trace, args.output_dir / 'ppo-training-trace.png')
    print((args.output_dir / 'holdout_summary.csv').read_text().rstrip(), flush=True)


if __name__ == '__main__':
    main()
