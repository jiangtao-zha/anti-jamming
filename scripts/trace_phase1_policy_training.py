"""Record a matched CPPO and Standard PPO training trace on archived simulation data."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
import multiprocessing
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


def run_trial(snapshot, train, holdout, total_rounds, trial):
    policy, mode, seed = trial
    torch.set_num_threads(4)
    rewards = train.reward
    trace = []

    def record(round_number, indices, actions):
        mean_reward = float(rewards[indices, actions].mean())
        trace.append({
            'policy': policy, 'initialization_seed': seed, 'round': round_number,
            'samples': len(indices), 'mean_rollout_reward': mean_reward,
            'mean_rollout_delta_sinr_db': float(train.metrics['delta_sinr_db'][indices, actions].mean()),
            'rollout_detection_rate': float(train.metrics['detected_after'][indices, actions].mean()),
        })
        if round_number % 50 == 0:
            print(f'{policy} seed {seed}, round {round_number}/{total_rounds}, sampled reward {mean_reward:.4f}',
                  flush=True)

    agent = fit_policy(snapshot, train, mode, seed, rounds=total_rounds, on_rollout=record)
    steps = int(agent.optimizer.state[agent.actor.discrete_head.weight]['step'].item())
    expected = total_rounds * PPO_EPOCHS * ((len(train.signal) + BATCH_SIZE - 1) // BATCH_SIZE)
    if steps != expected:
        raise ValueError(f'{policy} performed {steps} optimizer steps, expected {expected}')
    print(f'{policy} seed {seed}: {total_rounds} recorded rounds, {steps} Adam steps', flush=True)
    scores = chosen_metrics(holdout, greedy_actions(agent, holdout))
    return trace, {'policy': policy, 'initialization_seed': seed, 'adam_steps': steps, **average_metrics(scores)}


def plot_trace(trace, path, total_rounds, sample_count, action_count):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    rounds = np.arange(1, total_rounds + 1)
    window = 25 if total_rounds >= 100 else 1
    fig, ax = plt.subplots(figsize=(9.6, 5.1))
    fig.subplots_adjust(left=0.116, right=0.945, bottom=0.15, top=0.777)
    fig.text(0.116, 0.936, 'CPPO and Standard PPO training', fontsize=22, weight='bold', color='#1A3047')
    fig.text(0.116, 0.863,
             f'Archived simulation  ·  {sample_count} observations per round  ·  {action_count} shared fixed actions',
             fontsize=10.5, color='#4B6173')
    for (policy, _), color, marker in zip(MODELS, ('#21629E', '#BA6433'), ('o', 's'), strict=True):
        runs = np.array([[row['mean_rollout_reward'] for row in trace
                          if row['policy'] == policy and row['initialization_seed'] == seed]
                         for seed in TRAIN_SEEDS])
        if window > 1:
            ax.plot(rounds, runs.mean(axis=0), color=color, linewidth=0.8, alpha=0.36)
            cumulative = np.pad(runs.cumsum(axis=1), ((0, 0), (1, 0)))
            starts = np.maximum(0, rounds - window)
            runs = (cumulative[:, rounds] - cumulative[:, starts]) / (rounds - starts)
            marker = None
        ax.fill_between(rounds, runs.min(axis=0), runs.max(axis=0), color=color, alpha=0.13, linewidth=0)
        ax.plot(rounds, runs.mean(axis=0), color=color, linewidth=2.4, marker=marker, markersize=3.8,
                label=policy)
    ax.set(xlim=(0.75, total_rounds + 0.25),
           xlabel='Training round', ylabel='Mean sampled reward')
    if total_rounds == UPDATES:
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.grid(axis='y', color='#E5EBF0', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    for name in ('left', 'bottom'):
        ax.spines[name].set_color('#BBC8D3')
    ax.tick_params(colors='#4B6173', width=0.8)
    ax.legend(loc='lower right', frameon=False, fontsize=10)
    caption = 'Lines show the mean of 3 seeds. Shading shows the min–max range.'
    if window > 1:
        caption = 'Thin lines show per-round means. Thick lines and seed ranges use a 25-round trailing mean.'
    fig.text(0.116, 0.045, caption, fontsize=9.4, color='#4B6173')
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', default=SOURCE, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--rounds', type=int, default=UPDATES, help='Training rounds per initialization')
    parser.add_argument('--workers', type=int, default=1, help='Independent trials to run in parallel')
    args = parser.parse_args()
    trials = [(policy, mode, seed) for policy, mode in MODELS for seed in TRAIN_SEEDS]
    if args.rounds < 1:
        parser.error('Training rounds must be positive')
    if not 1 <= args.workers <= len(trials):
        parser.error(f'Workers must be between 1 and {len(trials)}')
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
    holdout = load_split(args.source_dir / 'holdout' / 'metrics.csv', snapshot, 'holdout')
    run = partial(run_trial, snapshot, train, holdout, args.rounds)
    if args.workers == 1:
        outcomes = list(map(run, trials))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            outcomes = list(pool.map(run, trials))
    trace = [row for trial_trace, _ in outcomes for row in trial_trace]
    final = [scores for _, scores in outcomes]
    write_rows(args.output_dir / 'training_trace.csv', trace)
    write_rows(args.output_dir / 'holdout_by_seed.csv', final)
    summary = []
    for policy, _ in MODELS:
        rows = [row for row in final if row['policy'] == policy]
        metrics = ('reward', 'delta_sinr_db', 'detected_after', 'false_peak_count_after')
        summary.append({'policy': policy, **{name: np.mean([row[name] for row in rows]) for name in metrics}})
    write_rows(args.output_dir / 'holdout_summary.csv', summary)
    plot_trace(trace, args.output_dir / 'ppo-training-trace.png', args.rounds, len(train.signal), len(env.actions))
    print((args.output_dir / 'holdout_summary.csv').read_text().rstrip(), flush=True)


if __name__ == '__main__':
    main()
