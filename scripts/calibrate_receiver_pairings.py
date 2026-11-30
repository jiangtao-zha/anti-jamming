"""Calibrate existing Phase 1 receiver presets on disjoint development and holdout sets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.validate_receiver_pairings import (
    BASELINE,
    EXTRA_ACTION,
    GAIN_FLOOR_DB,
    TARGET_FLOOR_DB,
    Matrix,
    holdout_evidence,
    read_matrix,
    write_rows,
)
from validate_evaluation import run_matrix


DEVELOPMENT_SEEDS = range(71000, 71024)
HOLDOUT_SEEDS = range(71400, 71464)
SCOPES = ('all', 10.0)
PROTECTED = {
    'AMNoiseGaiJam': EXTRA_ACTION,
    'FMNoiseSaopin': 'WLN',
    'NoiseProductJamming': 'qpzh',
}
RESERVED_FAMILIES = {'FDC', 'WLN', 'qpzh'}
VARIANTS = {
    'WLN par1=0.1': ('WLN', {'par1': 0.1, 'par2': 6}),
    'WLN par1=0.6': ('WLN', {'par1': 0.6, 'par2': 6}),
    'WLN par1=1.0': ('WLN', {'par1': 1.0, 'par2': 6}),
    'WLN order=4': ('WLN', {'par1': 0.3, 'par2': 4}),
    'FDC strength=0.4': ('FrequencyDomainCanceller', {'cancellation_strength': 0.4}),
    'FDC strength=1.0': ('FrequencyDomainCanceller', {'cancellation_strength': 1.0}),
    'qpzh 8 segments': ('qpzh', {'m': 4, 'n': 2}),
    'qpzh 12 segments': ('qpzh', {'m': 6, 'n': 2}),
    'qpzh 20 segments': ('qpzh', {'m': 10, 'n': 2}),
    'qpzh 24 segments': ('qpzh', {'m': 8, 'n': 3}),
    'qpzh half reconstruction': ('qpzh', {'m': 8, 'n': 2, 'reconstruction_strength': 0.5}),
}


def family(action):
    return 'FDC' if action == EXTRA_ACTION else action.split()[0]


def subset_actions(matrix, actions, scenes):
    indices = [i for i, action in enumerate(matrix.actions) if action in actions]
    return Matrix(
        tuple(matrix.actions[index] for index in indices), matrix.strengths, matrix.seeds,
        {
            scene: {field: data[..., indices] for field, data in matrix.scenes[scene].items()}
            for scene in scenes
        },
    )


def verify_reference(reference, expanded):
    old_actions = subset_actions(expanded, reference.actions, expanded.scenes)
    if (reference.actions, reference.strengths, reference.seeds, reference.scenes.keys()) != (
        old_actions.actions, old_actions.strengths, old_actions.seeds, old_actions.scenes.keys()
    ):
        raise ValueError('Expanded development matrix does not match the reference trial keys')
    for scene, metrics in reference.scenes.items():
        for metric, data in metrics.items():
            if not np.array_equal(data, old_actions.scenes[scene][metric]):
                raise ValueError(f'Reference changed for {scene}, {metric}')


def freeze_choices(matrix, reference_actions):
    choices = []
    identity = matrix.actions.index(BASELINE)
    single_idx = matrix.strengths.index(10.0)
    for scene, metrics in matrix.scenes.items():
        if scene in PROTECTED:
            choices.append({'scene': scene, 'selection_scope': 'all', 'candidate': PROTECTED[scene],
                            'origin': 'prior'})
            continue
        for scope, window in zip(SCOPES, (slice(None), slice(single_idx, single_idx + 1))):
            gains = metrics['delta_sinr_db'][:, window].mean(axis=(0, 1))
            pd = metrics['detected_after'][:, window].mean(axis=(0, 1))
            target = metrics['target_only_response_change_db'][:, window].mean(axis=(0, 1))
            erased = metrics['target_erased'][:, window].any(axis=(0, 1))
            eligible = [
                i for i, action in enumerate(matrix.actions)
                if action != 'FrFT' and pd[i] >= pd[identity] and target[i] > TARGET_FLOOR_DB
                and not erased[i] and gains[i] > GAIN_FLOOR_DB
            ]
            rank_key = lambda i: (gains[i], matrix.actions[i] in reference_actions)
            best = max(eligible, key=rank_key, default=identity)
            original = max((matrix.actions.index(action) for action in reference_actions), key=rank_key)
            choices.append({
                'scene': scene, 'selection_scope': scope, 'candidate': matrix.actions[best],
                'origin': 'calibration', 'development_gain_db': float(gains[best]),
                'development_reference_best': matrix.actions[original],
                'development_reference_gain_db': float(gains[original]),
            })
    return choices


def make_manifest(path, reference, development):
    verify_reference(reference, development)
    if development.seeds != tuple(DEVELOPMENT_SEEDS):
        raise ValueError('Unexpected development seeds')
    if set(development.actions) != set(reference.actions) | set(VARIANTS):
        raise ValueError('Development actions differ from the registered sweep')
    return {
        'development_metrics_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'development_seeds': list(DEVELOPMENT_SEEDS),
        'holdout_seeds': list(HOLDOUT_SEEDS),
        'strengths': list(development.strengths),
        'scenes': list(development.scenes),
        'reference_actions': list(reference.actions),
        'variant_settings': {
            name: {'adapter': adapter, 'params': params} for name, (adapter, params) in VARIANTS.items()
        },
        'choices': freeze_choices(development, reference.actions),
    }


def evaluate_choices(matrix, manifest):
    if matrix.seeds != tuple(manifest['holdout_seeds']):
        raise ValueError('Unexpected holdout seeds')
    if matrix.strengths != tuple(manifest['strengths']) or set(matrix.scenes) != set(manifest['scenes']):
        raise ValueError('Holdout scenes or strengths differ from the frozen manifest')
    references = set(manifest['reference_actions'])
    if set(matrix.actions) != references | set(manifest['variant_settings']):
        raise ValueError('Holdout actions differ from the frozen manifest')
    rows = []
    for choice in manifest['choices']:
        scene, candidate = choice['scene'], choice['candidate']
        same_family = {action for action in matrix.actions if family(action) == family(candidate)}
        alternatives = {
            'all_actions': set(matrix.actions),
            'reference': references | {candidate},
            'other_families': (set(matrix.actions) - same_family) | {BASELINE, candidate},
        }
        comparisons = {
            kind: holdout_evidence(
                subset_actions(matrix, actions, [scene]),
                [{**choice, 'representative': choice['origin'] == 'prior'}],
            )
            for kind, actions in alternatives.items()
        }
        for full, original, other in zip(
            comparisons['all_actions'], comparisons['reference'], comparisons['other_families'], strict=True
        ):
            if choice['selection_scope'] != 'all' and full['jsr_db'] != choice['selection_scope']:
                continue
            rows.append({
                **full, 'origin': choice['origin'], 'family': family(candidate),
                'selection_scope': choice['selection_scope'], 'tuned': candidate in VARIANTS,
                'reference_runner_up': original['runner_up_to_candidate'],
                'reference_margin_db': original['margin_db'],
                'reference_lower_db': original['margin_lower_db'], 'reference_pass': original['passed'],
                'other_family_runner_up': other['runner_up_to_candidate'],
                'family_margin_db': other['margin_db'],
                'family_lower_db': other['margin_lower_db'], 'family_pass': other['passed'],
                'distinct_from_prior': family(candidate) not in RESERVED_FAMILIES | {BASELINE},
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('development', 'holdout'))
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    root = args.output_dir
    result_dir = root / args.stage
    if result_dir.exists():
        parser.error(f'Choose a fresh result path to preserve {result_dir}')
    reference = read_matrix(root / 'baseline' / 'metrics.csv')
    development_path = root / 'development' / 'metrics.csv'
    frozen_path = root / 'frozen_candidates.json'

    if args.stage == 'development':
        run_matrix(result_dir, list(DEVELOPMENT_SEEDS), include_calibrated_fdc=True, extra_actions=VARIANTS)
        frozen = make_manifest(development_path, reference, read_matrix(development_path))
        frozen_path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + '\n')
        for row in frozen['choices']:
            print(row['origin'], row['scene'], row['selection_scope'], row['candidate'], flush=True)
        return

    frozen = json.loads(frozen_path.read_text())
    if frozen != make_manifest(development_path, reference, read_matrix(development_path)):
        parser.error('Frozen candidate file differs from the development record or runner settings')
    extra_actions = {
        name: (spec['adapter'], spec['params']) for name, spec in frozen['variant_settings'].items()
    }
    run_matrix(result_dir, frozen['holdout_seeds'], include_calibrated_fdc=True, extra_actions=extra_actions)
    rows = evaluate_choices(read_matrix(result_dir / 'metrics.csv'), frozen)
    write_rows(result_dir / 'pairing_evidence.csv', rows)
    for row in rows:
        if row['jsr_db'] == row['selection_scope']:
            print(f"{row['origin']} {row['scene']} {row['jsr_db']}: {row['candidate']}, "
                  f"gain={row['gain_db']:+.3f}, reference lower={row['reference_lower_db']:+.3f}, "
                  f"family lower={row['family_lower_db']:+.3f}, family pass={row['family_pass']}")


if __name__ == '__main__':
    main()
