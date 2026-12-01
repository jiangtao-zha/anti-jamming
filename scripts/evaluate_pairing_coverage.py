"""Evaluate receiver pairing coverage on shared, fingerprinted Phase 1 trials."""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from anti_jamming.receiver_denoising import shrink_short_time_spectrum, shrink_spectral_peaks
from configs.phase1_radar import get_phase1_radar_params
from scripts.calibrate_receiver_pairings import PROTECTED, RESERVED_FAMILIES, VARIANTS, family, subset_actions
from scripts.validate_receiver_pairings import (
    BASELINE, GAIN_FLOOR_DB, TARGET_FLOOR_DB, holdout_evidence, read_matrix, write_rows,
)
from validate_evaluation import JAMMERS, configuration_fingerprint, run_matrix


DEVELOPMENT_SEEDS = range(73200, 73224)
HOLDOUT_SEEDS = range(73600, 73648)
STRENGTHS = (0.0, 10.0, 20.0, 30.0)
NEW_ACTIONS = {
    'SpectralShrinkage light': (shrink_spectral_peaks, {'strength': 0.35}),
    'SpectralShrinkage strong': (shrink_spectral_peaks, {'strength': 0.7}),
    'STFTShrinkage light': (shrink_short_time_spectrum, {'strength': 0.1}),
    'STFTShrinkage strong': (shrink_short_time_spectrum, {'strength': 0.2}),
}


def configurations():
    return {level: get_phase1_radar_params({'JSR_dB': level}) for level in STRENGTHS}


def load_audited(path, seeds):
    matrix = read_matrix(path)
    if matrix.seeds != tuple(seeds) or matrix.strengths != STRENGTHS or set(matrix.scenes) != set(JAMMERS):
        raise ValueError(f'Unexpected trial keys in {path}')

    expected = {level: configuration_fingerprint(config) for level, config in configurations().items()}
    fingerprints = {}
    outputs = defaultdict(dict)
    with path.open(newline='') as handle:
        for row in csv.DictReader(handle):
            trial = (row['jammer'], float(row['jsr_db']), int(row['seed']))
            if row['config_sha256'] != expected[trial[1]]:
                raise ValueError(f'Simulation configuration drift for {trial}')
            if fingerprints.setdefault(trial, row['trial_sha256']) != row['trial_sha256']:
                raise ValueError(f'Actions did not share the same input for {trial}')
            if row['evaluation_status'] == 'PASS':
                if not row['output_sha256']:
                    raise ValueError(f'Missing output fingerprint for {trial}')
                outputs[row['algorithm']][trial] = row['output_sha256']
    return matrix, outputs, len(fingerprints)


def freeze_choices(matrix):
    rows = []
    identity = matrix.actions.index(BASELINE)
    scopes = [('all', slice(None)), *[(jsr, slice(i, i + 1)) for i, jsr in enumerate(matrix.strengths)]]
    for scene, metrics in matrix.scenes.items():
        for scope, levels in scopes:
            gain = metrics['delta_sinr_db'][:, levels].mean(axis=(0, 1))
            pd = metrics['detected_after'][:, levels].mean(axis=(0, 1))
            target = metrics['target_only_response_change_db'][:, levels].mean(axis=(0, 1))
            erased = metrics['target_erased'][:, levels].any(axis=(0, 1))
            eligible = [i for i, action in enumerate(matrix.actions) if action != 'FrFT'
                        and gain[i] > GAIN_FLOOR_DB and pd[i] >= pd[identity]
                        and target[i] > TARGET_FLOOR_DB and not erased[i]]
            best = max(eligible, key=lambda i: (gain[i], matrix.actions[i] not in NEW_ACTIONS), default=identity)
            rows.append({'scene': scene, 'scope': scope, 'candidate': matrix.actions[best], 'source': 'development'})
    rows.extend({'scene': scene, 'scope': scope, 'candidate': action, 'source': 'prior'}
                for scene, action in PROTECTED.items() for scope in ('all', 10.0))
    return rows


def scope_result(matrix, choice, allowed):
    reduced = subset_actions(matrix, allowed | {choice['candidate'], BASELINE}, [choice['scene']])
    return next(row for row in holdout_evidence(reduced, [{**choice, 'representative': False}])
                if row['jsr_db'] == choice['scope'])


def score_choices(matrix, choices):
    rows = []
    actions = set(matrix.actions)
    for choice in choices:
        candidate = choice['candidate']
        group = family(candidate)
        full = scope_result(matrix, choice, actions)
        other = scope_result(matrix, choice, {action for action in actions if family(action) != group})
        identity_pass = candidate != BASELINE and scope_result(matrix, choice, {BASELINE})['passed']
        if candidate in NEW_ACTIONS:
            reference = scope_result(matrix, choice, actions - set(NEW_ACTIONS))
        else:
            reference = full
        rows.append({
            **choice, 'family': group, 'gain_db': full['gain_db'],
            'identity_pd': full['identity_pd'], 'candidate_pd': full['candidate_pd'],
            'target_only_db': full['target_only_db'], 'false_peak_delta': full['false_peak_delta'],
            'peak_error_delta_bins': full['peak_error_delta_bins'], 'pass_vs_identity': identity_pass,
            'best_holdout_action': full['holdout_best'], 'exact_lower_db': full['margin_lower_db'],
            'family_runner_up': other['runner_up_to_candidate'], 'family_lower_db': other['margin_lower_db'],
            'pass_vs_families': other['passed'],
            'pass_vs_reference': reference['passed'] if candidate in NEW_ACTIONS else '',
            'new_family': group not in (RESERVED_FAMILIES | {BASELINE}) and other['passed'],
        })
    return rows


def action_menu(actions, development, holdout):
    groups = defaultdict(list)
    for action in actions:
        digest = (family(action), tuple(sorted(development[action].items())), tuple(sorted(holdout[action].items())))
        groups[digest].append(action)
    aliases = {}
    for group in groups.values():
        first, *duplicates = sorted(group)
        aliases.update({other: first for other in duplicates})
    return {'retained_actions': [action for action in actions if action not in aliases], 'equivalent_aliases': aliases}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def manifest(path, development):
    return {
        'development_sha256': sha256(path.read_bytes()).hexdigest(),
        'development_seeds': list(DEVELOPMENT_SEEDS), 'holdout_seeds': list(HOLDOUT_SEEDS),
        'configurations': configurations(), 'actions': list(development.actions),
        'new_actions': {name: {'method': function.__name__, **params}
                        for name, (function, params) in NEW_ACTIONS.items()},
        'choices': freeze_choices(development),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('development', 'holdout'))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.output_dir
    stage_dir = root / args.stage
    dev_path = root / 'development' / 'metrics.csv'
    frozen_path = root / 'frozen_choices.json'
    actions = VARIANTS | NEW_ACTIONS
    if stage_dir.exists():
        parser.error(f'Choose a fresh result directory to preserve {stage_dir}')

    if args.stage == 'development':
        run_matrix(stage_dir, list(DEVELOPMENT_SEEDS), include_calibrated_fdc=True,
                   extra_actions=actions, audit_inputs=True)
        development, _, trials = load_audited(dev_path, DEVELOPMENT_SEEDS)
        choices = manifest(dev_path, development)
        write_json(frozen_path, choices)
        print(f'Development: {trials} common trials, {len(development.actions)} actions', flush=True)
        return

    frozen = json.loads(frozen_path.read_text())
    development, dev_output, dev_trials = load_audited(dev_path, DEVELOPMENT_SEEDS)
    if frozen != json.loads(json.dumps(manifest(dev_path, development))):
        parser.error('Frozen choices or simulation configuration differ from the development record')
    run_matrix(stage_dir, list(HOLDOUT_SEEDS), include_calibrated_fdc=True,
               extra_actions=actions, audit_inputs=True)
    holdout, output, trials = load_audited(stage_dir / 'metrics.csv', HOLDOUT_SEEDS)
    if development.actions != holdout.actions:
        raise ValueError('Action lists differ between development and holdout')
    evidence = score_choices(holdout, frozen['choices'])
    write_rows(stage_dir / 'pairing_evidence.csv', evidence)
    menu = action_menu(holdout.actions, dev_output, output)
    write_json(stage_dir / 'proposed_action_menu.json', menu)
    write_json(stage_dir / 'audit_summary.json', {
        'development_trials_verified': dev_trials, 'holdout_trials_verified': trials,
        'actions_evaluated': len(holdout.actions), 'retained_actions': len(menu['retained_actions']),
        'configuration_hashes': {level: configuration_fingerprint(config)
                                 for level, config in configurations().items()},
    })
    print(f'Holdout: {trials} common trials, {len(holdout.actions)} actions', flush=True)


if __name__ == '__main__':
    main()
