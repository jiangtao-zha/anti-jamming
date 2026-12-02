"""Train CNN and MLP PPO on the same abstract Markov mode task."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from rl_framework.discrete_markov import CATEGORY_COUNT, LEVEL_COUNT, MODE_COUNT, DiscreteMarkovEnv
from rl_framework.ppo_agent import PPOAgent
from rl_framework.utils import RolloutBuffer


HISTORY = 8
CHANNELS = CATEGORY_COUNT + LEVEL_COUNT + 1
EPOCHS = 4
TRAIN_SEEDS = (42, 43, 44)
EVAL_SEEDS = range(10_000, 10_024)
MODELS = (('CPPO (CNN)', True), ('Standard PPO (MLP)', False))
FIXED_ACTION = MODE_COUNT // 2


def synthetic_reward(state, action):
    """Measure distance to a synthetic reference, with zero mode switching cost."""
    reference = (3 * state.category + 2 * state.level + state.variant) % MODE_COUNT
    return 1.0 - abs(reference - action) / (MODE_COUNT - 1)


def make_agent(cnn, batch_steps):
    context_size = 2 if cnn else CHANNELS * HISTORY + 2
    config = SimpleNamespace(
        antijam_list=tuple(range(MODE_COUNT)), device='cpu', max_continuous_dim=0,
        conv_out_dim=64 - (2 if cnn else 0), fc_hidden_dim=64, log_std_min=-20, log_std_max=2,
        lr=0.001, gamma=0.99, gae_lambda=0.95, eps_clip=0.2, K_epochs=EPOCHS, minibatch_size=batch_steps,
        entropy_coef=0.01, value_clip=False, value_clip_eps=0.2, max_grad_norm=0.5,
    )
    mode = 'signal_and_jammer' if cnn else 'jammer_only'
    agent = PPOAgent((CHANNELS, HISTORY), context_size, config, input_mode=mode, continuous_action=False)
    # Use the same normalization for individual decisions and complete rollouts.
    agent.feature_extractor.eval()
    with torch.no_grad():
        agent.feature_extractor(torch.zeros(1, CHANNELS, HISTORY), torch.zeros(1, context_size))
    registered = {id(param) for group in agent.optimizer.param_groups for param in group['params']}
    missing = [param for param in agent.feature_extractor.parameters() if id(param) not in registered]
    if missing:
        agent.optimizer.add_param_group({'params': missing})
    return agent


def observation(history, state, steps, length, cnn):
    entry = np.zeros(CHANNELS, dtype=np.float32)
    entry[state.category] = 1
    entry[CATEGORY_COUNT + state.level] = 1
    entry[-1] = state.variant
    # Keep earlier samples immutable while the rollout buffer still holds them.
    history = np.concatenate((history[:, 1:], entry[:, None]), axis=1)
    remaining = (length - steps) / length
    context = np.array([state.mode / (MODE_COUNT - 1), remaining], dtype=np.float32)
    if not cnn:
        context = np.concatenate((history.ravel(), context))
    return history, {'signal': history, 'jammer_onehot': context}


@torch.no_grad()
def greedy_action(agent, inputs):
    tensors = (torch.from_numpy(inputs[key]).unsqueeze(0) for key in ('signal', 'jammer_onehot'))
    features = agent.feature_extractor(*tensors)
    return int(agent.actor(features)[0].logits.argmax(dim=-1).item())


def episode(env, seed, agent, cnn, buffer=None, trace=None):
    state = env.reset(seed=seed)
    history = np.zeros((CHANNELS, HISTORY), dtype=np.float32)
    total = 0.0
    for t in range(env.episode_length):
        history, inputs = observation(history, state, t, env.episode_length, cnn)
        if agent is None:
            action = FIXED_ACTION
        elif buffer is None:
            action = greedy_action(agent, inputs)
        else:
            action, continuous, logprob, value = agent.select_action(inputs)
        following, done = env.step(action)
        reward = synthetic_reward(state, action)
        total += reward
        if buffer is not None:
            buffer.store(inputs['signal'], inputs['jammer_onehot'], action, continuous, logprob, reward, done, value)
            trace.append({'episode_seed': seed, 'episode_step': t + 1,
                          'category': state.category + 1, 'level': state.level, 'variant': state.variant,
                          'previous_mode': state.mode, 'action': action, 'next_category': following.category + 1,
                          'next_level': following.level, 'next_variant': following.variant, 'next_mode': following.mode,
                          'reward': reward, 'done': done})
        state = following
    return total / env.episode_length


def evaluate(env, agent=None, cnn=False):
    return float(np.mean([episode(env, seed, agent, cnn) for seed in EVAL_SEEDS]))


def train(env, policy, cnn, seed, batch_steps, updates):
    torch.manual_seed(seed)
    agent = make_agent(cnn, batch_steps)
    buffer = RolloutBuffer()
    trace = []
    scores = [{'policy': policy, 'seed': seed, 'training_steps': 0,
               'training_reward': None, 'heldout_reward': evaluate(env, agent, cnn)}]
    episode_number = 0
    for _ in range(updates):
        rewards = []
        for _ in range(batch_steps // env.episode_length):
            rewards.append(episode(env, seed * 1_000 + episode_number, agent, cnn, buffer, trace))
            episode_number += 1
        agent.update(buffer)
        scores.append({'policy': policy, 'seed': seed, 'training_steps': len(trace),
                       'training_reward': float(np.mean(rewards)), 'heldout_reward': evaluate(env, agent, cnn)})
    optimizer_steps = int(agent.optimizer.state[agent.actor.discrete_head.weight]['step'].item())
    if len(trace) != updates * batch_steps or optimizer_steps != updates * EPOCHS:
        raise RuntimeError('Training interaction count or optimizer count differs from the budget')
    print(f'{policy} seed {seed}: {len(trace)} interactions, {optimizer_steps} Adam steps, '
          f'held-out reward {scores[-1]["heldout_reward"]:.4f}', flush=True)
    return ([{'policy': policy, 'seed': seed, 'training_step': i, **row}
             for i, row in enumerate(trace, start=1)], scores)


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_scores(scores, fixed_reward, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, (training, holdout) = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout='constrained')
    fig.suptitle('PPO on a synthetic Markov task', fontsize=19, fontweight='bold')
    for (policy, _), color, marker in zip(MODELS, ('#21629E', '#BA6433'), ('o', 's'), strict=True):
        runs = [[row for row in scores if row['policy'] == policy and row['seed'] == seed] for seed in TRAIN_SEEDS]
        steps = np.array([row['training_steps'] for row in runs[0]])
        train_means = np.array([[row['training_reward'] for row in run[1:]] for run in runs])
        heldout = np.array([[row['heldout_reward'] for row in run] for run in runs])
        training.plot(steps[1:], train_means.mean(axis=0), marker=marker, color=color, linewidth=1.8, label=policy)
        holdout.fill_between(steps, heldout.min(axis=0), heldout.max(axis=0), color=color, alpha=0.15, linewidth=0)
        holdout.plot(steps, heldout.mean(axis=0), marker=marker, color=color, linewidth=1.8)
    holdout.axhline(fixed_reward, color='#466957', linestyle='--', linewidth=1.6, label='Fixed mode')
    training.set_title('Training rollouts', loc='left', fontsize=12)
    holdout.set_title('24 shared held-out episodes', loc='left', fontsize=12)
    fig.supylabel('Mean reward per step')
    holdout.set_xlabel('Training environment steps per seed')
    holdout.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for ax in (training, holdout):
        ax.grid(axis='y', color='#E5EBF1')
        ax.spines[['top', 'right']].set_visible(False)
    training.legend(frameon=False, loc='best')
    holdout.legend(frameon=False, loc='best')
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--config', type=Path, help='Optional JSON configuration for DiscreteMarkovEnv')
    parser.add_argument('--training-steps', type=int, default=200, help='Budget per seed, rounded down to complete rollouts')
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Choose a fresh output directory')
    try:
        config = json.loads(args.config.read_text()) if args.config else {}
        env = DiscreteMarkovEnv(**config)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    batch_steps = max(2, env.episode_length)
    updates = args.training_steps // batch_steps
    if updates < 1:
        parser.error(f'Training budget must allow a complete rollout of {batch_steps} steps')
    torch.set_num_threads(1)
    trace, scores, summary = [], [], []
    for policy, cnn in MODELS:
        final = []
        for seed in TRAIN_SEEDS:
            run_trace, run_scores = train(env, policy, cnn, seed, batch_steps, updates)
            trace.extend(run_trace)
            scores.extend(run_scores)
            final.append(run_scores[-1]['heldout_reward'])
        summary.append({'policy': policy, 'training_steps': batch_steps * updates, 'heldout_reward': float(np.mean(final))})
    fixed = evaluate(env)
    summary.append({'policy': 'Fixed mode', 'training_steps': 0, 'heldout_reward': fixed})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / 'training_trajectory.csv', trace)
    write_csv(args.output_dir / 'training_checkpoints.csv', scores)
    write_csv(args.output_dir / 'evaluation_summary.csv', summary)
    plot_scores(scores, fixed, args.output_dir / 'markov-training.png')
    print((args.output_dir / 'evaluation_summary.csv').read_text().rstrip())


if __name__ == '__main__':
    main()
