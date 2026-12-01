#!/usr/bin/env python3
"""Run the Phase 1 algorithm evaluation contract matrix."""

import argparse
import csv
from hashlib import sha256
import json
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path

import numpy as np

from anti_jamming.adapters import get_antijam_func
from configs.phase1_radar import get_phase1_radar_params
from unified_framework import JammerLoader, RadarEnvironment
from utils.evaluation import evaluate_algorithm_output, evaluate_target_preservation
from utils.test_contract import _audit_algorithm_input, _jammer_contract, _whitelist_radar_par


JAMMERS = [
    'FMZuse', 'FMNoiseAimedJam', 'FMNoiseSaopin', 'AMNoiseGaiJam',
    'SMSP', 'NoiseProductJamming', 'NoiseConvolutionJamming',
]
ALGORITHMS = ['Identity', 'WLN', 'FDC', 'adapt_filter', 'FrFT', 'qpzh']
ALGORITHM_TYPES = {
    'WLN': 'WLN',
    'FDC': 'FrequencyDomainCanceller',
    'adapt_filter': 'adapt_filter',
    'FrFT': 'frft_filter',
    'qpzh': 'qpzh',
}
ALGORITHM_PARAMS = {
    'WLN': {'par1': 0.3, 'par2': 6},
    'FDC': {'cancellation_strength': 0.8},
    'adapt_filter': {'par1': 0.01},
    'FrFT': {'mask_threshold': 0.1},
    'qpzh': {'m': 8, 'n': 2},
}


def _write_csv(path, rows):
    rows = list(rows)
    if not rows:
        path.write_text('')
        return
    with path.open('w', newline='') as handle:
        fields = list(dict.fromkeys(field for row in rows for field in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _mean(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) not in ('', None)]
    return float(np.mean(values)) if values else float('nan')


def _std(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) not in ('', None)]
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def _ci95(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) not in ('', None)]
    if len(values) < 2:
        return 0.0
    return float(1.96 * np.std(values, ddof=1) / np.sqrt(len(values)))


def _rate(rows, key):
    values = [bool(row[key]) for row in rows]
    return float(np.mean(values)) if values else float('nan')


def _conclusion(rows, algorithm):
    if algorithm == 'adapt_filter':
        return 'Blocked oracle-risk'
    valid = [row for row in rows if row['interface_ok']]
    if not valid:
        return 'Interface FAIL'
    if algorithm == 'Identity':
        return 'Baseline'
    delta = _mean(valid, 'delta_sinr_db')
    delta_ci = _ci95(valid, 'delta_sinr_db')
    pd_before = _rate(valid, 'detected_before')
    pd_after = _rate(valid, 'detected_after')
    false_before = _mean(valid, 'false_peak_count_before')
    false_after = _mean(valid, 'false_peak_count_after')
    error_before = _mean(valid, 'peak_error_before')
    error_after = _mean(valid, 'peak_error_after')
    loss = _mean(valid, 'target_only_response_change_db')
    if (delta > 0.2 and delta - delta_ci >= 0.0
            and pd_after >= pd_before and loss > -1.0):
        return 'Recommended'
    if (false_after < false_before or error_after < error_before) and pd_after >= pd_before:
        return 'Conditional'
    if delta >= -0.2 and pd_after >= pd_before and loss >= -1.0:
        return 'Neutral'
    return 'Harmful/Not demonstrated'


def signal_fingerprint(*arrays):
    digest = sha256()
    for array in arrays:
        values = np.ascontiguousarray(array)
        digest.update(f'{values.shape}:{values.dtype}:'.encode())
        digest.update(values.view(np.uint8))
    return digest.hexdigest()


def configuration_fingerprint(config):
    return sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def run_matrix(output_dir, seeds, *, include_calibrated_fdc=False, extra_actions=None, audit_inputs=False):
    algorithms = list(ALGORITHMS)
    algorithm_types = dict(ALGORITHM_TYPES)
    algorithm_params = dict(ALGORITHM_PARAMS)
    if include_calibrated_fdc:
        name = 'Calibrated FDC'
        algorithms.append(name)
        algorithm_types[name] = 'FrequencyDomainCancellerCalibrated'
        # Frozen Task 034 settings, applied to every scene and every split.
        algorithm_params[name] = {'cancellation_strength': 1.0, 'regularization': 0.05}

    for name, (adapter, params) in (extra_actions or {}).items():
        if name in algorithms:
            raise ValueError(f'Extra action overlaps a reference action: {name}')
        algorithms.append(name)
        algorithm_types[name] = adapter
        algorithm_params[name] = params

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = []
    oracle_notes = []
    for jammer_type in JAMMERS:
        for jsr_db in (0.0, 10.0, 20.0, 30.0):
            config = get_phase1_radar_params({'JSR_dB': jsr_db})
            radar_env = RadarEnvironment(config)
            target_template = radar_env.generate_target_signal()
            for seed in seeds:
                jammer = JammerLoader.load(jammer_type)
                generated = jammer.generate(
                    target_signal=target_template,
                    config=config,
                    jsr_db=jsr_db,
                    seed=seed,
                )
                received = generated['received']
                target = generated['target']
                fingerprints = {}
                if audit_inputs:
                    contract = _jammer_contract(generated, jsr_db)
                    if not contract['jammer_comparable']:
                        raise ValueError(f'Inconsistent JSR for {jammer_type}, {jsr_db}, {seed}: {contract}')
                    fingerprints = {
                        'config_sha256': configuration_fingerprint(config),
                        'trial_sha256': signal_fingerprint(received, target, target_template, target_template),
                        'measured_jsr_db': contract['measured_jsr_db'],
                    }
                case_input_keys = set()
                for algorithm in algorithms:
                    radar_par = _whitelist_radar_par(config, received.copy(), target_template)
                    target_only_par = _whitelist_radar_par(config, target.copy(), target_template)
                    input_keys = radar_par.keys() | target_only_par.keys()
                    case_input_keys.update(input_keys)
                    audit = _audit_algorithm_input(input_keys)
                    if audit['oracle_input_status'] != 'PASS':
                        raise ValueError(f"Evaluation-only fields in algorithm input: {audit['forbidden_keys_present']}")
                    if audit_inputs:
                        packed = (radar_par['Srt_matrix'][0], target_only_par['Srt_matrix'][0],
                                  radar_par['St_base'], target_only_par['St_base'])
                        if signal_fingerprint(*packed) != fingerprints['trial_sha256']:
                            raise ValueError(f'Algorithm input differs from common observation: {algorithm}')

                    base = {
                        'jammer': jammer_type,
                        'algorithm': algorithm,
                        'jsr_db': jsr_db,
                        'seed': seed,
                        'interface_ok': False,
                        'oracle_target_idx_passed': 'target_idx' in input_keys,
                        'oracle_jammer_info_passed': 'jam_info' in input_keys,
                        **audit,
                        **fingerprints,
                    }
                    if algorithm == 'adapt_filter':
                        base['evaluation_status'] = 'BLOCKED_ORACLE'
                        raw_rows.append(base)
                        continue

                    tracemalloc.start()
                    tracemalloc.reset_peak()
                    started = time.perf_counter()
                    try:
                        if algorithm == 'Identity':
                            processed = radar_par['Srt_matrix'][0]
                            processed_target = target_only_par['Srt_matrix'][0]
                            processed_template = radar_par['St_base']
                            clean_template = target_only_par['St_base']
                        else:
                            adapter = algorithm_types[algorithm]
                            func = adapter if callable(adapter) else get_antijam_func(adapter)
                            processed, processed_template = func(
                                radar_par, **algorithm_params[algorithm]
                            )
                            processed = np.asarray(processed)[0]
                            processed_target, clean_template = func(
                                target_only_par, **algorithm_params[algorithm]
                            )
                            processed_target = np.asarray(processed_target)[0]
                        target_metrics = evaluate_target_preservation(
                            target, processed_target, config
                        )
                        runtime_ms = (time.perf_counter() - started) * 1000.0
                        _, peak_memory = tracemalloc.get_traced_memory()
                        metrics = evaluate_algorithm_output(
                            target,
                            received,
                            processed,
                            config,
                            runtime_ms=runtime_ms,
                            memory_usage_bytes=peak_memory,
                        )
                        base.update(metrics)
                        base.update(target_metrics)
                        if audit_inputs:
                            base['output_sha256'] = signal_fingerprint(
                                processed, processed_target, processed_template, clean_template
                            )
                        base['evaluation_status'] = 'PASS'
                    except Exception as exc:
                        base.update({
                            'evaluation_status': 'INTERFACE_FAIL',
                            'error': repr(exc),
                            'runtime_ms': (time.perf_counter() - started) * 1000.0,
                            'memory_usage_bytes': tracemalloc.get_traced_memory()[1],
                        })
                    finally:
                        tracemalloc.stop()
                    raw_rows.append(base)
                if seed == seeds[0]:
                    oracle_notes.append({
                        'jammer': jammer_type,
                        'jsr_db': jsr_db,
                        'algorithms': ','.join(algorithms),
                        'target_idx_in_radar_par': 'target_idx' in case_input_keys,
                        'jam_info_in_radar_par': 'jam_info' in case_input_keys,
                        'true_jammer_signal_in_radar_par': 'true_jammer_signal' in case_input_keys,
                        'adapt_filter_target_idx_dependency': True,
                        'oracle_status': 'blocked_for_fair_comparison',
                        **_audit_algorithm_input(case_input_keys),
                    })

    metrics_path = output_dir / 'metrics.csv'
    _write_csv(metrics_path, raw_rows)
    _write_csv(output_dir / 'oracle_check.csv', oracle_notes)

    grouped = defaultdict(list)
    for row in raw_rows:
        grouped[(row['jammer'], row['algorithm'], row['jsr_db'])].append(row)
    summary = []
    for (jammer, algorithm, jsr_db), rows in grouped.items():
        valid = [row for row in rows if row['interface_ok']]
        summary.append({
            'Jammer': jammer,
            'Algorithm': algorithm,
            'JSR_dB': jsr_db,
            'Trials': len(rows),
            'InterfacePassRate': _rate(rows, 'interface_ok'),
            'Pd_before': _rate(valid, 'detected_before') if valid else 0.0,
            'Pd_after': _rate(valid, 'detected_after') if valid else 0.0,
            'MeanDeltaSINR_dB': _mean(valid, 'delta_sinr_db') if valid else float('nan'),
            'DeltaSINR_std_dB': _std(valid, 'delta_sinr_db') if valid else float('nan'),
            'DeltaSINR_ci95_dB': _ci95(valid, 'delta_sinr_db') if valid else float('nan'),
            'MeanPeakError_before': _mean(valid, 'peak_error_before') if valid else float('nan'),
            'MeanPeakError_after': _mean(valid, 'peak_error_after') if valid else float('nan'),
            'MeanFalsePeak_before': _mean(valid, 'false_peak_count_before') if valid else float('nan'),
            'MeanFalsePeak_after': _mean(valid, 'false_peak_count_after') if valid else float('nan'),
            'MeanWindowPeakChange_dB': _mean(valid, 'target_window_peak_change_db') if valid else float('nan'),
            'MeanReferenceResponseVsClean_dB': _mean(valid, 'processed_reference_response_vs_clean_db') if valid else float('nan'),
            'MeanTargetOnlyResponseChange_dB': _mean(valid, 'target_only_response_change_db') if valid else float('nan'),
            'TargetOnlyResponseChange_std_dB': _std(valid, 'target_only_response_change_db') if valid else float('nan'),
            'TargetOnlyResponseChange_ci95_dB': _ci95(valid, 'target_only_response_change_db') if valid else float('nan'),
            'Pd_after_ci95': _ci95(valid, 'detected_after') if valid else float('nan'),
            'MeanRuntime_ms': _mean(valid, 'runtime_ms') if valid else float('nan'),
            'Conclusion': _conclusion(valid, algorithm),
        })
    _write_csv(output_dir / 'summary.csv', summary)

    all_grouped = defaultdict(list)
    for row in raw_rows:
        all_grouped[(row['jammer'], row['algorithm'])].append(row)
    matrix = []
    for (jammer, algorithm), rows in all_grouped.items():
        valid = [row for row in rows if row['interface_ok']]
        matrix.append({
            'Jammer': jammer,
            'Algorithm': algorithm,
            'DeltaSINR_dB': _mean(valid, 'delta_sinr_db') if valid else float('nan'),
            'Pd_before': _rate(valid, 'detected_before') if valid else 0.0,
            'Pd_after': _rate(valid, 'detected_after') if valid else 0.0,
            'PeakError_before': _mean(valid, 'peak_error_before') if valid else float('nan'),
            'PeakError_after': _mean(valid, 'peak_error_after') if valid else float('nan'),
            'FalsePeak_before': _mean(valid, 'false_peak_count_before') if valid else float('nan'),
            'FalsePeak_after': _mean(valid, 'false_peak_count_after') if valid else float('nan'),
            'DeltaSINR_std_dB': _std(valid, 'delta_sinr_db') if valid else float('nan'),
            'DeltaSINR_ci95_dB': _ci95(valid, 'delta_sinr_db') if valid else float('nan'),
            'WindowPeakChange_dB': _mean(valid, 'target_window_peak_change_db') if valid else float('nan'),
            'ReferenceResponseVsClean_dB': _mean(valid, 'processed_reference_response_vs_clean_db') if valid else float('nan'),
            'TargetOnlyResponseChange_dB': _mean(valid, 'target_only_response_change_db') if valid else float('nan'),
            'TargetOnlyResponseChange_ci95_dB': _ci95(valid, 'target_only_response_change_db') if valid else float('nan'),
            'Pd_after_ci95': _ci95(valid, 'detected_after') if valid else float('nan'),
            'Conclusion': _conclusion(valid, algorithm),
        })
    _write_csv(output_dir / 'algorithm_matrix.csv', matrix)
    _write_csv(output_dir / 'algorithm_applicability_matrix.csv', matrix)
    _write_csv(output_dir / 'algorithm_jsr_matrix.csv', summary)
    _write_csv(
        output_dir / 'identity_baseline.csv',
        [row for row in summary if row['Algorithm'] == 'Identity'],
    )
    return raw_rows, summary, matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', default='results/phase1/evaluation')
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--seed-start', type=int, default=42)
    parser.add_argument('--include-calibrated-fdc', action='store_true')
    args = parser.parse_args()
    if args.seeds < 1 or args.seed_start < 0:
        parser.error('--seeds must be positive and --seed-start must be nonnegative')
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    raw_rows, summary, matrix = run_matrix(
        Path(args.output_dir), seeds, include_calibrated_fdc=args.include_calibrated_fdc
    )
    print(f'cases={len(raw_rows)} summary_rows={len(summary)} matrix_rows={len(matrix)}')
    attempted = [row for row in raw_rows if row['evaluation_status'] != 'BLOCKED_ORACLE']
    print(f'interface_pass_rate={np.mean([row["interface_ok"] for row in attempted]):.4f}')
    print(f'oracle_blocked_cases={len(raw_rows) - len(attempted)}')


if __name__ == '__main__':
    main()
