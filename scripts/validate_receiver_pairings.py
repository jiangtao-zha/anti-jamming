#!/usr/bin/env python3
"""Freeze scene winners on development data and test their paired holdout margins."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__:
    from .validate_action_crossover import paired_gap
else:
    from validate_action_crossover import paired_gap


BASELINE = 'Identity'
EXTRA_ACTION = 'Calibrated FDC'
GAIN_FLOOR_DB = 0.2
TARGET_FLOOR_DB = -1.0
BEFORE_FIELDS = ('sinr_before_db', 'detected_before', 'peak_error_before', 'false_peak_count_before')
METRICS = (
    'delta_sinr_db', 'detected_after', 'target_only_response_change_db',
    'peak_error_after', 'false_peak_count_after', 'target_erased',
)


@dataclass(frozen=True)
class Matrix:
    actions: tuple[str, ...]
    strengths: tuple[float, ...]
    seeds: tuple[int, ...]
    scenes: dict[str, dict[str, np.ndarray]]  # Arrays are [seed, strength, action].


def read_matrix(path):
    cases = defaultdict(dict)
    with path.open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row['evaluation_status'] == 'BLOCKED_ORACLE':
                continue
            case = (row['jammer'], float(row['jsr_db']), int(row['seed']))
            action = row['algorithm']
            if (row['evaluation_status'], row['oracle_input_status'], row['interface_ok']) != (
                'PASS', 'PASS', 'True'
            ):
                raise ValueError(f'Invalid evaluation for {case}, {action}')
            if action in cases[case]:
                raise ValueError(f'Duplicate evaluation for {case}, {action}')
            cases[case][action] = row

    scene_names = sorted({scene for scene, _, _ in cases})
    strengths = tuple(sorted({strength for _, strength, _ in cases}))
    seeds = tuple(sorted({seed for _, _, seed in cases}))
    actions = tuple(sorted({action for case in cases.values() for action in case}))
    if not {BASELINE, EXTRA_ACTION} < set(actions) or len(seeds) < 2:
        raise ValueError('Expected Identity, Calibrated FDC, other actions, and at least two seeds')

    scenes = {}
    for scene in scene_names:
        data = np.empty((len(seeds), len(strengths), len(actions), len(METRICS)))
        for seed_idx, seed in enumerate(seeds):
            for strength_idx, strength in enumerate(strengths):
                key = (scene, strength, seed)
                entries = cases.get(key, {})
                if entries.keys() != set(actions):
                    raise ValueError(f'Incomplete action set for {key}')
                identity = entries[BASELINE]
                if float(identity['delta_sinr_db']) != 0.0:
                    raise ValueError(f'Nonzero Identity gain for {key}')
                for action_idx, action in enumerate(actions):
                    row = entries[action]
                    if any(row[field] != identity[field] for field in BEFORE_FIELDS):
                        raise ValueError(f'Actions have different before metrics for {key}, {action}')
                    response = float(row['target_only_response_change_db'])
                    erased = row['target_preservation_status'] == 'TARGET_ERASED'
                    if not np.isfinite(response) and not erased:
                        raise ValueError(f'Invalid target preservation for {key}, {action}')
                    data[seed_idx, strength_idx, action_idx] = (
                        float(row['delta_sinr_db']),
                        {'False': 0.0, 'True': 1.0}[row['detected_after']],
                        response,
                        float(row['peak_error_after']),
                        float(row['false_peak_count_after']),
                        erased,
                    )
        scenes[scene] = {metric: data[..., idx] for idx, metric in enumerate(METRICS)}
        for metric in ('delta_sinr_db', 'peak_error_after', 'false_peak_count_after'):
            if not np.isfinite(scenes[scene][metric]).all():
                raise ValueError(f'Nonfinite {metric} for {scene}')
    return Matrix(actions, strengths, seeds, scenes)


def development_choices(matrix):
    rows = []
    representatives = {}
    for scene, data in matrix.scenes.items():
        means = data['delta_sinr_db'].mean(axis=(0, 1))
        ranks = np.argsort(-means, kind='stable')
        winner, second = ranks[:2]
        original = next(index for index in ranks if matrix.actions[index] != EXTRA_ACTION)
        row = {
            'scene': scene,
            'original_winner': matrix.actions[original],
            'original_gain_db': means[original],
            'candidate': matrix.actions[winner],
            'gain_db': means[winner],
            'runner_up': matrix.actions[second],
            'margin_db': means[winner] - means[second],
        }
        rows.append(row)
        name = row['candidate']
        previous = representatives.get(name)
        if name != BASELINE and (previous is None or row['margin_db'] > previous['margin_db']):
            representatives[name] = row

    selected_scenes = {row['scene'] for row in representatives.values()}
    return [{**row, 'representative': row['scene'] in selected_scenes} for row in rows]


def holdout_evidence(matrix, choices):
    rng = np.random.default_rng(48821)
    identity = matrix.actions.index(BASELINE)
    scopes = [('all', slice(None))]
    scopes.extend((strength, slice(idx, idx + 1)) for idx, strength in enumerate(matrix.strengths))
    rows = []
    for choice in choices:
        scene = choice['scene']
        data = matrix.scenes[scene]
        candidate = matrix.actions.index(choice['candidate'])
        other_indices = [idx for idx in range(len(matrix.actions)) if idx != candidate]
        for strength, window in scopes:
            gains_by_strength = data['delta_sinr_db'][:, window, :]
            gains = gains_by_strength.mean(axis=1)
            mean_gains = gains.mean(axis=0)
            runner_up = max(other_indices, key=mean_gains.__getitem__)
            # Resample seed blocks so a seed reused across strengths stays paired.
            margin, lower = paired_gap(gains, candidate, rng)
            pd = data['detected_after'][:, window, :].mean(axis=(0, 1))
            target = data['target_only_response_change_db'][:, window, candidate]
            erased = data['target_erased'][:, window, candidate].any()
            peak_errors = data['peak_error_after'][:, window, :].mean(axis=(0, 1))
            false_peaks = data['false_peak_count_after'][:, window, :].mean(axis=(0, 1))
            passed = (
                candidate != identity and mean_gains[candidate] > GAIN_FLOOR_DB and lower > 0.0
                and pd[candidate] >= pd[identity] and not erased and target.mean() > TARGET_FLOOR_DB
            )
            rows.append({
                'scene': scene, 'jsr_db': strength, 'candidate': choice['candidate'],
                'representative': choice['representative'], 'passed': passed,
                'holdout_best': matrix.actions[int(mean_gains.argmax())],
                'runner_up_to_candidate': matrix.actions[runner_up],
                'gain_db': mean_gains[candidate], 'margin_db': margin, 'margin_lower_db': lower,
                'identity_pd': pd[identity], 'candidate_pd': pd[candidate],
                'target_only_db': target.mean(), 'target_erased': bool(erased),
                'peak_error_delta_bins': peak_errors[candidate] - peak_errors[identity],
                'false_peak_delta': false_peaks[candidate] - false_peaks[identity],
                'samples': gains_by_strength.shape[0] * gains_by_strength.shape[1],
            })
    return rows


def write_rows(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--holdout', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()

    development = read_matrix(args.development)
    choices = development_choices(development)
    holdout = read_matrix(args.holdout) if args.holdout else None
    if holdout:
        if (development.actions, development.strengths, development.scenes.keys()) != (
            holdout.actions, holdout.strengths, holdout.scenes.keys()
        ):
            parser.error('Development and holdout must have identical scenes, strengths, and actions')
        if set(development.seeds).intersection(holdout.seeds):
            parser.error('Development and holdout must use disjoint seeds')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / 'development_choices.csv', choices)
    for row in choices:
        print(f"{row['scene']}: {row['original_winner']} -> {row['candidate']} "
              f"(development margin {row['margin_db']:+.3f} dB)")
    if not holdout:
        return

    evidence = holdout_evidence(holdout, choices)
    write_rows(args.output_dir / 'holdout_evidence.csv', evidence)
    representatives = [row for row in evidence if row['representative'] and row['jsr_db'] == 'all']
    for row in representatives:
        status = 'PASS' if row['passed'] else 'FAIL'
        print(f"{status}: {row['scene']} -> {row['candidate']} "
              f"(holdout margin {row['margin_db']:+.3f}, lower {row['margin_lower_db']:+.3f} dB)")
    print(f"Confirmed distinct pairings: {sum(row['passed'] for row in representatives)}")


if __name__ == '__main__':
    main()
