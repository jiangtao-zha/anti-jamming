"""General frequency-domain denoising candidates for the offline benchmark."""

import numpy as np
from scipy import ndimage, signal


def shrink_spectral_peaks(radar_par, *, strength):
    """Shrink narrow spectral outliers relative to a local power background."""
    samples = radar_par['Srt_matrix']
    window = min(256, samples.shape[-1])
    bins, power = signal.welch(samples, nperseg=window, return_onesided=False,
                               detrend=False, axis=-1)
    local_power = ndimage.median_filter(power, size=(1, 21), mode='wrap')
    floor = np.maximum(local_power, np.finfo(float).tiny)
    weights = np.sqrt(np.minimum(1.0, 2.0 * floor / np.maximum(power, floor)))
    frequencies = np.fft.fftfreq(samples.shape[-1])
    gains = np.stack([np.interp(frequencies, bins, row, period=1.0) for row in weights])
    filtered = np.fft.ifft(np.fft.fft(samples, axis=-1) * gains, axis=-1)
    return samples + strength * (filtered - samples), radar_par['St_base']


def shrink_short_time_spectrum(radar_par, *, strength):
    """Shrink local spectrogram outliers relative to each bin's temporal median."""
    samples = radar_par['Srt_matrix']
    length = samples.shape[-1]
    window = min(128, length)
    overlap = 3 * window // 4
    _, _, coefficients = signal.stft(samples, nperseg=window, noverlap=overlap,
                                     return_onesided=False, axis=-1)
    magnitude = np.abs(coefficients)
    median = np.median(magnitude, axis=-1, keepdims=True)
    floor = np.maximum(median, np.finfo(float).eps)
    gains = np.minimum(1.0, 2.5 * floor / np.maximum(magnitude, floor))
    _, filtered = signal.istft(coefficients * gains, nperseg=window, noverlap=overlap,
                                input_onesided=False)
    return samples + strength * (filtered[..., :length] - samples), radar_par['St_base']
