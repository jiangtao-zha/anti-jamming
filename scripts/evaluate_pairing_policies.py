"""Compare project PPO policies using frozen Phase 1 simulation scores."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from configs.phase1_radar import get_phase1_radar_params
from rl_framework.config import Config
from rl_framework.expert import ExpertPolicy
from rl_framework.ppo_agent import PPOAgent
from rl_framework.utils import RolloutBuffer, preprocess_raw_iq
from scripts.validate_receiver_pairings import read_matrix, write_rows
from unified_framework import JammerLoader, RadarEnvironment
from utils.evaluation import evaluate_algorithm_output


TRAIN_SEEDS = (42, 43, 44)
UPDATES = 24
PPO_EPOCHS = 3
BATCH_SIZE = 96
FIELDS = ('delta_sinr_db', 'detected_after', 'false_peak_count_after', 'peak_error_after')


@dataclass(frozen=True)
class Split:
    signal: np.ndarray
    onehot: np.ndarray
    metrics: dict[str, np.ndarray]
    shape: tuple[int, int, int]  # scene, simulation seed, strength

    @property
    def reward(self):
        return self.metrics['delta_sinr_db'] + 2.0 * self.metrics['detected_after']


def verify_paths(snapshot):
    paths = {}
    for name, entry in snapshot['files'].items():
        path = Path(entry['path'])
        if sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Snapshot input hash mismatch: {path}')
        paths[name] = path
    return paths


def load_split(path, snapshot, split_name):
    matrix = read_matrix(path)
    scenes = tuple(snapshot['scenes'])
    if (tuple(matrix.scenes), matrix.actions, matrix.seeds, matrix.strengths) != (
        scenes, tuple(snapshot['actions']), tuple(snapshot[f'{split_name}_seeds']), tuple(snapshot['strengths'])
    ):
        raise ValueError(f'Trial or action keys differ from the frozen snapshot: {path}')

    with path.open(newline='') as handle:
        baselines = {
            (row['jammer'], int(row['seed']), float(row['jsr_db'])): row
            for row in csv.DictReader(handle) if row['algorithm'] == 'Identity'
        }
    configs = {strength: get_phase1_radar_params({'JSR_dB': strength}) for strength in matrix.strengths}
    templates = {strength: RadarEnvironment(config).generate_target_signal() for strength, config in configs.items()}
    shape = (len(scenes), len(matrix.seeds), len(matrix.strengths))
    signal = []
    for scene in scenes:
        for seed in matrix.seeds:
            for strength, config in configs.items():
                generated = JammerLoader.load(scene).generate(
                    target_signal=templates[strength], config=config, jsr_db=strength, seed=seed,
                )
                received = generated['received']
                before = evaluate_algorithm_output(generated['target'], received, received, config)
                row = baselines[(scene, seed, strength)]
                if not (
                    np.isclose(before['sinr_before_db'], float(row['sinr_before_db']), rtol=0, atol=1e-9)
                    and before['detected_before'] == (row['detected_before'] == 'True')
                    and before['false_peak_count_before'] == int(row['false_peak_count_before'])
                    and before['peak_error_before'] == int(row['peak_error_before'])
                ):
                    raise ValueError(f'Regenerated input disagrees with the frozen Identity record for {scene}, '
                                     f'{seed}, {strength}')
                signal.append(preprocess_raw_iq(received, Config.state_len))

    onehot = np.eye(len(scenes), dtype=np.float32).repeat(shape[1] * shape[2], axis=0)
    metrics = {
        field: np.stack([matrix.scenes[scene][field] for scene in scenes]).reshape(-1, len(matrix.actions))
        for field in FIELDS
    }
    return Split(np.stack(signal), onehot, metrics, shape)


def make_policy(snapshot, train, mode):
    cfg = Config()
    cfg.antijam_list = snapshot['actions']
    cfg.device = 'cpu'
    cfg.K_epochs = PPO_EPOCHS
    cfg.minibatch_size = BATCH_SIZE
    agent = PPOAgent(train.signal.shape[1:], train.shape[0], cfg, input_mode=mode, continuous_action=False)
    # The CNN projection is allocated by its first forward pass.
    agent.feature_extractor.eval()
    with torch.no_grad():
        agent.feature_extractor(torch.from_numpy(train.signal[:1]), torch.from_numpy(train.onehot[:1]))
    registered = {id(parameter) for group in agent.optimizer.param_groups for parameter in group['params']}
    missing = [parameter for parameter in agent.feature_extractor.parameters() if id(parameter) not in registered]
    if missing:
        agent.optimizer.add_param_group({'params': missing})
    agent.feature_extractor.train()
    return agent


@torch.no_grad()
def batch_actions(agent, split, indices, *, greedy):
    feature = agent.feature_extractor(
        torch.from_numpy(split.signal[indices]), torch.from_numpy(split.onehot[indices]),
    )
    distribution, _, _ = agent.actor(feature)
    action = distribution.logits.argmax(dim=-1) if greedy else distribution.sample()
    return action.numpy(), distribution.log_prob(action).numpy(), agent.critic(feature).squeeze(-1).numpy()


def fit_policy(snapshot, train, mode, seed, *, rounds=UPDATES, on_rollout=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    agent = make_policy(snapshot, train, mode)
    reward = train.reward
    buffer = RolloutBuffer()
    unused_action = np.empty(0, dtype=np.float32)
    for round_number in range(1, rounds + 1):
        order = rng.permutation(len(train.signal))
        for start in range(0, len(order), BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            actions, logprobs, values = batch_actions(agent, train, indices, greedy=False)
            for index, action, logprob, value in zip(indices, actions, logprobs, values, strict=True):
                buffer.store(train.signal[index], train.onehot[index], action, unused_action, logprob,
                             reward[index, action], True, value)
        if on_rollout is not None:
            on_rollout(round_number, order, np.asarray(buffer.discrete_actions))
        agent.update(buffer)
    agent.feature_extractor.eval()
    return agent


def greedy_actions(agent, split):
    order = np.arange(len(split.signal))
    return np.concatenate([
        batch_actions(agent, split, order[start:start + BATCH_SIZE], greedy=True)[0]
        for start in range(0, len(order), BATCH_SIZE)
    ])


def expert_actions(snapshot, split):
    cfg = Config()
    cfg.antijam_list = snapshot['actions']
    cfg.jammer_list = snapshot['scenes']
    cfg.expert_rules = {scene: (action, []) for scene, action in snapshot['expert_by_scene'].items()}
    if set(cfg.expert_rules) != set(cfg.jammer_list) or any(
        action not in cfg.antijam_list for action, _ in cfg.expert_rules.values()
    ):
        raise ValueError('The frozen expert must specify one valid action for each scene')
    policy = ExpertPolicy(cfg)
    return np.array([policy.select_action({'jammer_onehot': state})[0] for state in split.onehot])


def chosen_metrics(split, actions):
    items = {**split.metrics, 'reward': split.reward}
    indices = np.arange(len(actions))
    return {field: values[indices, actions].reshape(split.shape) for field, values in items.items()}


def average_metrics(metrics, selector=slice(None)):
    return {field: float(values[selector].mean()) for field, values in metrics.items()}


def summarize(outputs, output_dir, scenes):
    mean_scores = {
        policy: {field: np.mean([result[field] for _, result in runs], axis=0) for field in (*FIELDS, 'reward')}
        for policy, runs in outputs.items()
    }
    write_rows(output_dir / 'policy_summary.csv', [
        {'policy': policy, **average_metrics(scores)} for policy, scores in mean_scores.items()
    ])
    write_rows(output_dir / 'policy_seed_metrics.csv', [
        {'policy': policy, 'training_seed': seed, **average_metrics(scores)}
        for policy, runs in outputs.items() for seed, scores in runs
    ])
    write_rows(output_dir / 'policy_by_scene.csv', [
        {'policy': policy, 'scene': name, **average_metrics(scores, index)}
        for policy, scores in mean_scores.items() for index, name in enumerate(scenes)
    ])

    rng = np.random.default_rng(37511)
    comparisons = []
    cppo = mean_scores['CPPO']
    for other in ('Standard PPO', 'Expert', 'Development category rule'):
        reference = mean_scores[other]
        gains = (cppo['reward'] - reference['reward']).mean(axis=(0, 2))
        draws = rng.integers(len(gains), size=(5000, len(gains)))
        low, high = np.quantile(gains[draws].mean(axis=1), (0.025, 0.975))
        other_runs = dict(outputs[other])
        comparisons.append({
            'comparison': f'CPPO minus {other}', 'reward_gap': gains.mean(),
            'ci95_low': low, 'ci95_high': high,
            'detection_rate_gap': (cppo['detected_after'] - reference['detected_after']).mean(),
            'positive_training_seeds': sum(
                (run['reward'] - other_runs.get(seed, reference)['reward']).mean() > 0
                for seed, run in outputs['CPPO']
            ),
        })
    write_rows(output_dir / 'paired_comparisons.csv', comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    snapshot = json.loads(args.snapshot.read_text())
    paths = verify_paths(snapshot)
    if set(snapshot['development_seeds']).intersection(snapshot['holdout_seeds']):
        parser.error('Development and holdout simulation seeds overlap')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error('Choose a fresh output directory')
    torch.set_num_threads(4)

    train = load_split(paths['development'], snapshot, 'development')
    print(f'Verified development observations: {len(train.signal)}', flush=True)
    learned = {'CPPO': [], 'Standard PPO': []}
    for policy, mode in (('CPPO', 'signal_and_jammer'), ('Standard PPO', 'jammer_only')):
        for seed in TRAIN_SEEDS:
            learned[policy].append((seed, fit_policy(snapshot, train, mode, seed)))
            print(f'{policy} completed seed {seed}', flush=True)

    holdout = load_split(paths['holdout'], snapshot, 'holdout')
    print(f'Verified holdout observations: {len(holdout.signal)}', flush=True)
    outputs = {
        policy: [(seed, chosen_metrics(holdout, greedy_actions(agent, holdout))) for seed, agent in agents]
        for policy, agents in learned.items()
    }
    outputs['Expert'] = [('fixed', chosen_metrics(holdout, expert_actions(snapshot, holdout)))]
    category_scores = train.reward.reshape(*train.shape, -1).mean(axis=(1, 2))
    category_actions = category_scores.argmax(axis=1)[holdout.onehot.argmax(axis=1)]
    outputs['Development category rule'] = [('fixed', chosen_metrics(holdout, category_actions))]
    summarize(outputs, args.output_dir, snapshot['scenes'])
    print(args.output_dir / 'policy_summary.csv', flush=True)


if __name__ == '__main__':
    main()
