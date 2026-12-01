"""Run fixed-action CPPO in the same Phase 1 simulator used by the offline matrix."""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from rl_framework.config import Config
from rl_framework.utils import preprocess_raw_iq
from scripts.evaluate_pairing_coverage import NEW_ACTIONS, VARIANTS, configurations
from scripts.evaluate_pairing_policies import TRAIN_SEEDS, fit_policy, load_split
from scripts.validate_receiver_pairings import BASELINE, write_rows
from unified_framework import JammerLoader, RadarEnvironment
from utils.evaluation import evaluate_algorithm_output, evaluate_target_preservation
from utils.test_contract import _audit_algorithm_input, _jammer_contract, _whitelist_radar_par
from validate_evaluation import JAMMERS, configuration_fingerprint, matrix_action_specs, process_matrix_action, signal_fingerprint


SOURCE = Path('results/phase1/task033_fix8_pairing_coverage')
FRESH_SEEDS = range(74000, 74024)
FIELDS = ('reward', 'delta_sinr_db', 'detected_after', 'false_peak_count_after', 'peak_error_after')
PARITY_NUMERIC = ('sinr_before_db', 'sinr_after_db', 'delta_sinr_db', 'target_only_response_change_db')
PARITY_DISCRETE = ('detected_after', 'false_peak_count_after', 'peak_error_after', 'target_preservation_status')


class Phase1OnlineEvaluator:
    """Generate single-pulse observations and execute fixed receiver actions on demand."""

    def __init__(self, frozen):
        self.configs = configurations()
        if json.loads(json.dumps(self.configs)) != frozen['configurations']:
            raise ValueError('Online simulator settings differ from the frozen offline configuration')
        specs = matrix_action_specs(include_calibrated_fdc=True, extra_actions=VARIANTS | NEW_ACTIONS)
        self.actions = tuple(frozen['actions'])
        if self.actions != tuple(sorted(set(specs) - {'adapt_filter'})):
            raise ValueError('Online action set differs from the frozen offline settings')
        if frozen['new_actions'] != {name: {'method': fn.__name__, **params}
                                     for name, (fn, params) in NEW_ACTIONS.items()}:
            raise ValueError('Online experimental settings differ from the frozen offline settings')
        self.specs = {name: specs[name] for name in self.actions}
        self.scenes = tuple(sorted(JAMMERS))
        self.templates = {level: RadarEnvironment(cfg).generate_target_signal() for level, cfg in self.configs.items()}
        self.labels = dict(zip(self.scenes, np.eye(len(self.scenes), dtype=np.float32), strict=True))

    def generate(self, scene, level, seed):
        cfg, template = self.configs[level], self.templates[level]
        generated = JammerLoader.load(scene).generate(target_signal=template, config=cfg, jsr_db=level, seed=seed)
        contract = _jammer_contract(generated, level)
        if not contract['jammer_comparable']:
            raise ValueError(f'Inconsistent simulated JSR for {scene}, {level}, {seed}: {contract}')
        return generated['received'], generated['target']

    def observe(self, scene, received):
        return preprocess_raw_iq(received, Config.state_len), self.labels[scene]

    def score(self, action, level, received, target):
        cfg, template = self.configs[level], self.templates[level]
        inputs = _whitelist_radar_par(cfg, received.copy(), template)
        clean = _whitelist_radar_par(cfg, target.copy(), template)
        audit = _audit_algorithm_input(inputs.keys() | clean.keys())
        if audit['oracle_input_status'] != 'PASS':
            raise ValueError(f"Evaluation-only fields passed to the receiver: {audit['forbidden_keys_present']}")
        spec = self.specs[action]
        processed, returned, processed_clean, returned_clean = process_matrix_action(action, spec, inputs, clean)
        scores = evaluate_algorithm_output(target, received, processed, cfg)
        scores.update(evaluate_target_preservation(target, processed_clean, cfg))
        scores['reward'] = scores['delta_sinr_db'] + 2.0 * scores['detected_after']
        scores['output_sha256'] = signal_fingerprint(processed, processed_clean, returned, returned_clean)
        return scores


@torch.no_grad()
def greedy_action(agent, observation):
    signal, label = (torch.from_numpy(value)[None] for value in observation)
    feature = agent.feature_extractor(signal, label)
    distribution, _, _ = agent.actor(feature)
    return int(distribution.logits.argmax(dim=-1).item())


def load_reference(path):
    with path.open(newline='') as handle:
        return {
            (row['jammer'], float(row['jsr_db']), int(row['seed']), row['algorithm']): row
            for row in csv.DictReader(handle) if row['evaluation_status'] == 'PASS'
        }


def verify_score(key, trial_sha, config_sha, live, archived):
    if (archived['trial_sha256'], archived['config_sha256']) != (trial_sha, config_sha):
        raise ValueError(f'Online input does not match the archived trial: {key}')
    for field in PARITY_NUMERIC:
        if not np.isclose(live[field], float(archived[field]), rtol=0, atol=1e-9):
            raise ValueError(f'Different scores for {key}, {field}: {live[field]} and {archived[field]}')
    for field in PARITY_DISCRETE:
        if str(live[field]) != archived[field]:
            raise ValueError(f'Different scores for {key}, {field}: {live[field]} and {archived[field]}')
    return live['output_sha256'] == archived['output_sha256']


def verify_action_catalog(env, seed, reference):
    checked = exact = 0
    for scene in env.scenes:
        for level, cfg in env.configs.items():
            received, target = env.generate(scene, level, seed)
            template = env.templates[level]
            trial_sha = signal_fingerprint(received, target, template, template)
            config_sha = configuration_fingerprint(cfg)
            for action in env.actions:
                key = (scene, level, seed, action)
                exact += verify_score(key, trial_sha, config_sha, env.score(action, level, received, target), reference[key])
                checked += 1
    return {'simulation_seed': seed, 'verified_action_calls': checked, 'exact_output_fingerprints': exact}


def run_cohort(env, agents, expert, seeds, cohort, reference=None):
    rows = []
    executions = 0
    exact_outputs = 0
    max_delta_difference = 0.0
    for scene in env.scenes:
        for seed in seeds:
            for level, cfg in env.configs.items():
                received, target = env.generate(scene, level, seed)
                observation = env.observe(scene, received)
                choices = [('Identity', 'fixed', BASELINE), ('Frozen expert', 'fixed', expert[scene])]
                choices.extend(('CPPO', init, env.actions[greedy_action(agent, observation)]) for init, agent in agents)
                template = env.templates[level]
                trial_sha = signal_fingerprint(received, target, template, template)
                config_sha = configuration_fingerprint(cfg)
                scores = {}
                for action in dict.fromkeys(action for _, _, action in choices):
                    live = env.score(action, level, received, target)
                    scores[action] = live
                    executions += 1
                    if reference is not None:
                        key = (scene, level, seed, action)
                        archived = reference[key]
                        exact_outputs += verify_score(key, trial_sha, config_sha, live, archived)
                        max_delta_difference = max(max_delta_difference,
                                                   abs(live['delta_sinr_db'] - float(archived['delta_sinr_db'])))
                for policy, init, action in choices:
                    rows.append({
                        'cohort': cohort, 'scene': scene, 'jsr_db': level, 'simulation_seed': seed,
                        'policy': policy, 'initialization_seed': init, 'action': action,
                        'trial_sha256': trial_sha, 'config_sha256': config_sha,
                        **{field: scores[action][field] for field in (*FIELDS, 'target_only_response_change_db')},
                    })
    audit = {'common_trials': len(env.scenes) * len(seeds) * len(env.configs), 'actual_action_calls': executions}
    if reference is not None:
        audit.update(exact_output_fingerprints=exact_outputs, max_delta_sinr_difference_db=max_delta_difference)
    return rows, audit


def summarize(rows, group_fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    return [{**dict(zip(group_fields, group, strict=True)), 'decisions': len(samples),
             **{field: float(np.mean([sample[field] for sample in samples])) for field in FIELDS}}
            for group, samples in groups.items()]


def paired_reward(rows):
    by_seed = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_seed[row['simulation_seed']][row['policy']].append(row['reward'])
    rng = np.random.default_rng(74024)
    result = []
    for peer in ('Frozen expert', 'Identity'):
        gaps = np.array([np.mean(v['CPPO']) - np.mean(v[peer]) for v in by_seed.values()])
        draws = rng.integers(len(gaps), size=(5000, len(gaps)))
        low, high = np.quantile(gaps[draws].mean(axis=1), (0.025, 0.975))
        result.append({'comparison': f'CPPO minus {peer}', 'reward_gap': gaps.mean(),
                       'ci95_low': low, 'ci95_high': high})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=SOURCE)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Choose a fresh output directory')
    dev_path = args.source_dir / 'development' / 'metrics.csv'
    holdout_path = args.source_dir / 'holdout' / 'metrics.csv'
    freeze_path = args.source_dir / 'frozen_choices.json'
    frozen = json.loads(freeze_path.read_text())
    if sha256(dev_path.read_bytes()).hexdigest() != frozen['development_sha256']:
        parser.error('Offline development matrix does not match its frozen hash')
    env = Phase1OnlineEvaluator(frozen)
    train_seeds, replay_seeds = frozen['development_seeds'], frozen['holdout_seeds']
    if not set(train_seeds).isdisjoint(replay_seeds) or not set(FRESH_SEEDS).isdisjoint(train_seeds + replay_seeds):
        parser.error('Simulation splits overlap')
    expert = {choice['scene']: choice['candidate'] for choice in frozen['choices']
              if choice['source'] == 'development' and choice['scope'] == 'all'}
    if set(expert) != set(env.scenes) or not set(expert.values()).issubset(env.actions):
        parser.error('Frozen expert must choose a valid setting for every scenario')
    snapshot = {'scenes': env.scenes, 'strengths': tuple(env.configs), 'actions': list(env.actions),
                'development_seeds': train_seeds}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    reference = load_reference(holdout_path)
    catalog = verify_action_catalog(env, replay_seeds[0], reference)
    print(f"All settings verified against offline records in {catalog['verified_action_calls']} calls", flush=True)
    train = load_split(dev_path, snapshot, 'development')
    agents = []
    for seed in TRAIN_SEEDS:
        agents.append((seed, fit_policy(snapshot, train, 'signal_and_jammer', seed)))
        print(f'CPPO fitted on the offline development split, initialization {seed}', flush=True)

    replay, parity = run_cohort(env, agents, expert, replay_seeds, 'same-seed replay', reference)
    print(f"Aligned replay verified on {parity['common_trials']} common trials", flush=True)
    fresh, fresh_audit = run_cohort(env, agents, expert, FRESH_SEEDS, 'fresh online')
    rows = replay + fresh
    write_rows(args.output_dir / 'online_decisions.csv', rows)
    write_rows(args.output_dir / 'online_summary.csv', summarize(rows, ('cohort', 'policy')))
    write_rows(args.output_dir / 'online_seed_metrics.csv', summarize(rows, ('cohort', 'policy', 'initialization_seed')))
    write_rows(args.output_dir / 'online_by_jsr.csv', summarize(rows, ('cohort', 'policy', 'jsr_db')))
    write_rows(args.output_dir / 'fresh_reward_comparison.csv', paired_reward(fresh))
    (args.output_dir / 'alignment_audit.json').write_text(json.dumps({
        'catalog_verified': catalog, 'replay': parity, 'fresh': fresh_audit, 'actions': list(env.actions),
        'fresh_simulation_seeds': list(FRESH_SEEDS),
        'frozen_choices_sha256': sha256(freeze_path.read_bytes()).hexdigest(),
    }, indent=2) + '\n')
    print((args.output_dir / 'online_summary.csv').read_text(), flush=True)


if __name__ == '__main__':
    main()
