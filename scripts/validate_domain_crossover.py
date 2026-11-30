#!/usr/bin/env python3
"""Compare processing domains on synthetic real-valued measurement traces."""

import numpy as np
from scipy import signal

from validate_action_crossover import ACTIONS as REFERENCE_ACTIONS
from validate_action_crossover import observe, paired_gap, run_suite


PRIMARY_SCENES = ('sparse_outliers', 'periodic_ripple', 'intermittent_ripple')
SCENES = ('background', *PRIMARY_SCENES, 'broadband_noise')
DEVELOPMENT_SEED = 61037
HOLDOUT_SEED = 94109
HOLDOUT_PER_LEVEL = 120


def observe_domain_suite(reference, scene, level, rng):
    if scene != 'intermittent_ripple':
        return observe(reference, scene, level, rng)

    observed = observe(reference, 'background', level, rng)
    amplitude_bounds = ((0.34, 0.56), (0.64, 0.94), (0.98, 1.45))[level]
    burst_locations = (((60, 133), (0.082, 0.118)), ((282, 347), (0.155, 0.285)))
    for start_bounds, frequency_bounds in burst_locations:
        width = int(rng.integers(48, 83))
        start = int(rng.integers(*start_bounds))
        frequency = rng.uniform(*frequency_bounds)
        phase = rng.uniform(0, 2 * np.pi)
        envelope = signal.windows.tukey(width, alpha=0.75)
        ripple = np.sin(2 * np.pi * frequency * np.arange(width) + phase)
        observed[start:start + width] += rng.uniform(*amplitude_bounds) * envelope * ripple
    return observed


def apply_two_global_notches(observed):
    freqs, power = signal.periodogram(observed, window='hann', nfft=4 * observed.size)
    peaks, _ = signal.find_peaks(power, distance=14)
    in_band = (freqs[peaks] >= 0.075) & (freqs[peaks] <= 0.35)
    peaks = peaks[in_band]
    chosen = peaks[np.argsort(power[peaks])[-2:][::-1]]
    result = observed.copy()
    for index in chosen:
        b, a = signal.iirnotch(freqs[index], Q=10, fs=1)
        result = signal.filtfilt(b, a, result)
    return result


def clip_local_spectrum(observed):
    freqs, _, coefficients = signal.stft(observed, nperseg=64, noverlap=48)
    magnitude = np.abs(coefficients)
    typical = np.median(magnitude, axis=1, keepdims=True)
    limit = 2.5 * np.maximum(typical, 0.005)
    in_band = (freqs >= 0.075) & (freqs <= 0.35)
    factors = np.minimum(1, limit / (magnitude + 1e-12))
    coefficients[in_band] *= factors[in_band]
    _, reconstructed = signal.istft(coefficients, nperseg=64, noverlap=48)
    return reconstructed[:observed.size]


ACTIONS = {
    'Identity': REFERENCE_ACTIONS['Identity'],
    'Median': REFERENCE_ACTIONS['Median'],
    'Notch': REFERENCE_ACTIONS['Notch'],
    'STFT': clip_local_spectrum,
    'Smooth': REFERENCE_ACTIONS['Smooth'],
    'TwoNotch': apply_two_global_notches,
}
DOMAINS = {
    'Median': 'time', 'Notch': 'frequency', 'STFT': 'time-frequency',
    'Smooth': 'time', 'TwoNotch': 'frequency',
}


def main():
    suite_options = {'scenes': SCENES, 'actions': ACTIONS, 'observation': observe_domain_suite}
    development = run_suite(DEVELOPMENT_SEED, trials_per_level=35, **suite_options)
    holdout = run_suite(HOLDOUT_SEED, trials_per_level=HOLDOUT_PER_LEVEL, **suite_options)
    names = list(ACTIONS)
    identity = names.index('Identity')
    rng = np.random.default_rng(77017)
    domains_passing = set()

    print('Synthetic sensor traces, holdout mean MSE improvement (dB)')
    print(f'{"Scene":<22}' + ''.join(f'{name:>11}' for name in names))
    for scene, scores in holdout.items():
        if not np.isfinite(scores).all() or not np.all(scores[:, identity] == 0):
            raise ValueError(f'Invalid scores or Identity baseline in {scene}')
        print(f'{scene:<22}' + ''.join(f'{mean:11.2f}' for mean in scores.mean(axis=0)))

    print('\nDevelopment choices evaluated on holdout')
    for scene in PRIMARY_SCENES:
        candidate = int(development[scene].mean(axis=0).argmax())
        scores = holdout[scene]
        means = scores.mean(axis=0)
        others = np.arange(len(names)) != candidate
        runner_up = max(np.flatnonzero(others), key=means.__getitem__)
        margin, lower = paired_gap(scores, candidate, rng)
        by_level = scores.reshape(3, HOLDOUT_PER_LEVEL, len(names)).mean(axis=1)
        level_gaps = (by_level[:, candidate, None] - by_level[:, others]).min(axis=1)
        formatted_gaps = ', '.join(f'{gap:+.2f}' for gap in level_gaps)
        winner = names[candidate]
        print(f'{scene}: {winner} vs {names[runner_up]}, gap={margin:.2f}, lower={lower:.2f} dB')
        print(f'  Gaps by intensity (dB): {formatted_gaps}')
        if candidate != identity and lower > 0:
            domains_passing.add(DOMAINS[winner])

    print(f'Confirmed distinct domains: {len(domains_passing)}/{len(PRIMARY_SCENES)}')
    return 0 if len(domains_passing) == len(PRIMARY_SCENES) else 1


if __name__ == '__main__':
    raise SystemExit(main())
