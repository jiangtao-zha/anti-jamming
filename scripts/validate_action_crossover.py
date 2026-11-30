#!/usr/bin/env python3
"""Verify action crossover on synthetic measurement traces."""

import numpy as np
from scipy import ndimage, signal


SAMPLE_COUNT = 512
SAMPLES = np.arange(SAMPLE_COUNT)
SCENES = ('background', 'sparse_outliers', 'periodic_ripple', 'broadband_noise')
DEVELOPMENT_SEED = 1729
HOLDOUT_SEED = 96371


def reference_trace(rng):
    frequencies = (rng.uniform(0.009, 0.021), rng.uniform(0.032, 0.064), rng.uniform(0.078, 0.106))
    amplitudes = (1.0, rng.uniform(0.30, 0.52), rng.uniform(0.10, 0.24))
    reference = np.zeros(SAMPLE_COUNT)
    for frequency, amplitude in zip(frequencies, amplitudes):
        phase = rng.uniform(0, 2 * np.pi)
        reference += amplitude * np.sin(2 * np.pi * frequency * SAMPLES + phase)
    return reference / np.sqrt(np.mean(reference**2))


def observe(reference, scene, level, rng):
    observed = reference + rng.normal(scale=rng.uniform(0.018, 0.040), size=SAMPLE_COUNT)
    if scene == 'sparse_outliers':
        count = (4, 7, 12)[level]
        indices = rng.choice(SAMPLE_COUNT, count, replace=False)
        low, high = ((1.7, 2.6), (2.4, 3.8), (3.7, 5.5))[level]
        observed[indices] += rng.uniform(low, high, count) * rng.choice((-1, 1), count)
    elif scene == 'periodic_ripple':
        frequency = rng.uniform(0.112, 0.30)
        phase = rng.uniform(0, 2 * np.pi)
        low, high = ((0.24, 0.41), (0.52, 0.80), (0.91, 1.24))[level]
        observed += rng.uniform(low, high) * np.sin(2 * np.pi * frequency * SAMPLES + phase)
    elif scene == 'broadband_noise':
        low, high = ((0.15, 0.25), (0.30, 0.45), (0.55, 0.75))[level]
        observed += rng.normal(scale=rng.uniform(low, high), size=SAMPLE_COUNT)
    return observed


def remove_periodic_ripple(observed):
    frequencies, power = signal.periodogram(observed, window='hann', nfft=4 * observed.size)
    search = (frequencies >= 0.075) & (frequencies <= 0.35)
    peak = frequencies[search][np.argmax(power[search])]
    b, a = signal.iirnotch(peak, Q=10, fs=1)
    return signal.filtfilt(b, a, observed)


ACTIONS = {
    'Identity': lambda observed: observed,
    'Median': lambda observed: ndimage.median_filter(observed, size=3, mode='reflect'),
    'Notch': remove_periodic_ripple,
    'Smooth': lambda observed: signal.savgol_filter(observed, window_length=11, polyorder=2),
}


def run_suite(seed, trials_per_level, *, scenes=SCENES, actions=ACTIONS, observation=observe):
    rng = np.random.default_rng(seed)
    suite = {}
    for scene in scenes:
        scores = []
        for level in range(3):
            for _ in range(trials_per_level):
                reference = reference_trace(rng)
                observed = observation(reference, scene, level, rng)
                baseline_mse = np.mean((observed - reference)**2)
                gains = []
                for action in actions.values():
                    output = action(observed.copy())
                    mse = np.mean((output - reference)**2)
                    gains.append(10 * np.log10(baseline_mse / max(mse, 1e-12)))
                scores.append(gains)
        suite[scene] = np.array(scores)
    return suite


def paired_gap(scores, candidate, rng):
    competitors = np.arange(scores.shape[1]) != candidate
    differences = scores[:, candidate, None] - scores[:, competitors]
    draws = rng.integers(0, len(scores), size=(2000, len(scores)))
    resampled_gaps = differences[draws].mean(axis=1).min(axis=1)
    return float(differences.mean(axis=0).min()), float(np.quantile(resampled_gaps, 0.025))


def main():
    development = run_suite(DEVELOPMENT_SEED, trials_per_level=30)
    holdout = run_suite(HOLDOUT_SEED, trials_per_level=80)
    names = list(ACTIONS)
    identity = names.index('Identity')
    rng = np.random.default_rng(3571)
    qualified = set()

    print('Holdout mean MSE improvement (dB)')
    print(f'{"Scene":<21}' + ''.join(f'{name:>10}' for name in names))
    for scene, scores in holdout.items():
        if not np.isfinite(scores).all() or not np.all(scores[:, identity] == 0):
            raise ValueError(f'Invalid scores or Identity baseline in {scene}')
        print(f'{scene:<21}' + ''.join(f'{mean:10.2f}' for mean in scores.mean(axis=0)))

    print('\nDevelopment-set choices evaluated on holdout')
    for scene in SCENES[1:]:
        candidate = int(development[scene].mean(axis=0).argmax())
        margin, lower = paired_gap(holdout[scene], candidate, rng)
        print(f'{scene:<21} {names[candidate]:<8} gap={margin:.2f} dB  lower={lower:.2f} dB')
        if candidate != identity and lower > 0:
            qualified.add(candidate)

    print(f'Confirmed distinct actions: {len(qualified)}/{len(SCENES) - 1}')
    return 0 if len(qualified) == len(SCENES) - 1 else 1


if __name__ == '__main__':
    raise SystemExit(main())
