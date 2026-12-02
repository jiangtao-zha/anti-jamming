"""Compare CNN and MLP PPO using a synthetic service queue and 200 training steps per seed."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from rl_framework.ppo_agent import PPOAgent
from rl_framework.utils import RolloutBuffer


EPISODE_STEPS = 20
TRAIN_STEPS = 200
HISTORY = 8
TRAIN_SEEDS = (42, 43, 44)
EVAL_SEEDS = range(10_000, 10_048)
POLICIES = ('CPPO (CNN)', 'Standard PPO (MLP)')
SERVICE = (1, 4)
EXTRA_COST = (0.0, 0.35)


class ServiceQueue:
    """A finite-horizon single queue with exogenous arrivals and controllable service."""

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        self.queued = int(rng.integers(3, 10))
        self.arrivals = rng.integers(0, 5, size=EPISODE_STEPS)
        self.step_number = 0
        self.history = np.zeros((2, HISTORY), dtype=np.float32)
        self.history[0, -1] = self.queued / 20
        return self.observation()

    def observation(self):
        remaining = (EPISODE_STEPS - self.step_number) / EPISODE_STEPS
        return self.history.copy(), np.array([remaining], dtype=np.float32)

    def step(self, action):
        if self.step_number >= EPISODE_STEPS:
            raise ValueError('Reset the queue before starting another episode')
        if action not in (0, 1):
            raise ValueError('Expected one of the two service levels')
        reward = -(0.10 * self.queued + EXTRA_COST[action])
        arrivals = int(self.arrivals[self.step_number])
        self.queued = max(0, self.queued - SERVICE[action]) + arrivals
        self.history = np.roll(self.history, -1, axis=1)
        self.history[:, -1] = (self.queued / 20, arrivals / 4)
        self.step_number += 1
        return self.observation(), reward, self.step_number == EPISODE_STEPS


def check_transitions():
    regular, fast = ServiceQueue(), ServiceQueue()
    start, clock = regular.reset(11)
    same_start, same_clock = fast.reset(11)
    np.testing.assert_array_equal(start, same_start)
    np.testing.assert_array_equal(clock, same_clock)
    assert np.array_equal(regular.arrivals, fast.arrivals)
    slow_next, _, slow_done = regular.step(0)
    fast_next, _, fast_done = fast.step(1)
    assert not (slow_done or fast_done)
    assert slow_next[0][0, -1] > fast_next[0][0, -1]
    q_regular, q_fast = regular.queued, fast.queued
    _, slow_reward, slow_done = regular.step(0)
    _, fast_reward, fast_done = fast.step(0)
    assert not (slow_done or fast_done)
    assert fast_reward > slow_reward
    print(f'Counterfactual next queue {q_regular} vs {q_fast}, following reward {slow_reward:.2f} vs {fast_reward:.2f}')


def make_agent(use_cnn):
    context_dim = 1 if use_cnn else 2 * HISTORY + 1
    config = SimpleNamespace(
        antijam_list=('regular service', 'fast service'), device='cpu', max_continuous_dim=0,
        conv_out_dim=64 - int(use_cnn), fc_hidden_dim=64, log_std_min=-20, log_std_max=2,
        lr=0.001, gamma=0.99, gae_lambda=0.95, eps_clip=0.2, K_epochs=4,
        minibatch_size=EPISODE_STEPS, entropy_coef=0.01, value_clip=False, value_clip_eps=0.2,
        max_grad_norm=0.5,
    )
    mode = 'signal_and_jammer' if use_cnn else 'jammer_only'
    agent = PPOAgent((2, HISTORY), context_dim, config, input_mode=mode, continuous_action=False)
    # Keep normalization consistent for single observations and training batches.
    agent.feature_extractor.eval()
    with torch.no_grad():
        agent.feature_extractor(torch.zeros(1, 2, HISTORY), torch.zeros(1, context_dim))
    registered = {id(param) for group in agent.optimizer.param_groups for param in group['params']}
    missing = [param for param in agent.feature_extractor.parameters() if id(param) not in registered]
    if missing:
        agent.optimizer.add_param_group({'params': missing})
    return agent


def agent_input(observation, use_cnn):
    history, time_left = observation
    context = time_left if use_cnn else np.concatenate((history.ravel(), time_left))
    return {'signal': history, 'jammer_onehot': context}


@torch.no_grad()
def evaluate(agent=None, use_cnn=False):
    totals = []
    env = ServiceQueue()
    for seed in EVAL_SEEDS:
        observation = env.reset(seed)
        total_reward = 0.0
        for _ in range(EPISODE_STEPS):
            if agent is None:
                action = int(env.queued >= 4 and env.step_number < EPISODE_STEPS - 1)
            else:
                state = agent_input(observation, use_cnn)
                inputs = (torch.from_numpy(state[key]).unsqueeze(0) for key in ('signal', 'jammer_onehot'))
                features = agent.feature_extractor(*inputs)
                action = int(agent.actor(features)[0].logits.argmax(dim=-1).item())
            observation, reward, done = env.step(action)
            total_reward += reward
        assert done
        totals.append(total_reward)
    return float(np.mean(totals))


def train(policy, use_cnn, seed):
    torch.manual_seed(seed)
    agent = make_agent(use_cnn)
    env = ServiceQueue()
    buffer = RolloutBuffer()
    trace = []
    scores = [{'policy': policy, 'seed': seed, 'training_steps': 0, 'mean_return': evaluate(agent, use_cnn)}]
    for episode in range(TRAIN_STEPS // EPISODE_STEPS):
        observation = env.reset(seed * 100 + episode)
        for step in range(EPISODE_STEPS):
            state = agent_input(observation, use_cnn)
            action, continuous, logprob, value = agent.select_action(state)
            observation, reward, done = env.step(action)
            assert done == (step == EPISODE_STEPS - 1)
            buffer.store(state['signal'], state['jammer_onehot'], action, continuous, logprob, reward, done, value)
            trace.append({'policy': policy, 'seed': seed, 'training_step': len(trace) + 1,
                          'episode': episode + 1, 'step_in_episode': step + 1, 'action': action,
                          'reward': reward, 'done': done})
        agent.update(buffer)
        scores.append({'policy': policy, 'seed': seed, 'training_steps': len(trace),
                       'mean_return': evaluate(agent, use_cnn)})
    steps = int(agent.optimizer.state[agent.actor.discrete_head.weight]['step'].item())
    assert len(trace) == TRAIN_STEPS and steps == 4 * (TRAIN_STEPS // EPISODE_STEPS)
    print(f'{policy} seed {seed}: {len(trace)} interactions, {steps} Adam steps, return {scores[-1]["mean_return"]:.3f}',
          flush=True)
    return trace, scores


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_scores(scores, expert, path):
    import matplotlib.pyplot as plt

    steps = np.arange(0, TRAIN_STEPS + 1, EPISODE_STEPS)
    fig, ax = plt.subplots(figsize=(9, 5.0), layout='constrained')
    ax.set_title('Multi-step PPO on a service queue', loc='left', fontsize=20, fontweight='bold', pad=36)
    ax.text(0, 1.045, '48 shared evaluation episodes per checkpoint  ·  3 training seeds',
            transform=ax.transAxes, color='#4B6173', fontsize=10)
    for policy, color, marker in zip(POLICIES, ('#21629E', '#BA6433'), ('o', 's'), strict=True):
        runs = np.array([[row['mean_return'] for row in scores if row['policy'] == policy and row['seed'] == seed]
                         for seed in TRAIN_SEEDS])
        ax.fill_between(steps, runs.min(axis=0), runs.max(axis=0), color=color, alpha=0.14, linewidth=0)
        ax.plot(steps, runs.mean(axis=0), color=color, marker=marker, linewidth=2.3, markersize=4, label=policy)
    ax.axhline(expert, color='#466957', linestyle='--', linewidth=1.7, label='Fixed rule')
    ax.set(xlabel='Training steps per seed', ylabel='Mean episode reward', xticks=steps)
    ax.grid(axis='y', color='#E5EBF1')
    ax.spines[['right', 'top']].set_visible(False)
    ax.legend(frameon=False, loc='lower right')
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Choose a fresh output directory')
    torch.set_num_threads(1)
    check_transitions()
    trace, scores = [], []
    for policy, use_cnn in zip(POLICIES, (True, False), strict=True):
        for seed in TRAIN_SEEDS:
            run_trace, run_scores = train(policy, use_cnn, seed)
            trace.extend(run_trace)
            scores.extend(run_scores)
    expert = evaluate()
    summary = [{'policy': policy, 'training_steps_per_seed': TRAIN_STEPS,
                'mean_return': float(np.mean([row['mean_return'] for row in scores
                                              if row['policy'] == policy and row['training_steps'] == TRAIN_STEPS]))}
               for policy in POLICIES]
    summary.append({'policy': 'Fixed rule', 'training_steps_per_seed': 0, 'mean_return': expert})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / 'training_steps.csv', trace)
    write_csv(args.output_dir / 'evaluation_checkpoints.csv', scores)
    write_csv(args.output_dir / 'evaluation_summary.csv', summary)
    plot_scores(scores, expert, args.output_dir / 'multistep-ppo-reward.png')
    print((args.output_dir / 'evaluation_summary.csv').read_text().rstrip())


if __name__ == '__main__':
    main()
