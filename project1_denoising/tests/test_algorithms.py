from __future__ import annotations

import numpy as np

from project1_denoising.algorithms.freq_domain import fft_threshold, spectral_subtraction, wavelet_denoise
from project1_denoising.algorithms.time_domain import moving_average, wiener_filter
from project1_denoising.train.make_dataset import NOISE_TYPES, _make_noise
from shared.metrics import snr


def _sample() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    t = np.linspace(0, 1, 16000, endpoint=False, dtype=np.float32)
    clean = (0.6 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    noisy = clean + 0.05 * rng.standard_normal(16000).astype(np.float32)
    return clean, noisy.astype(np.float32)


def test_time_domain_algorithms_shape_dtype() -> None:
    clean, noisy = _sample()
    for fn in [moving_average, lambda x: wiener_filter(x, sr=16000)]:
        out = fn(noisy)
        assert out.shape == noisy.shape
        assert out.dtype == np.float32
        _ = snr(clean, out)


def test_freq_domain_algorithms_shape_dtype() -> None:
    clean, noisy = _sample()
    outs = [
        fft_threshold(noisy, sr=16000),
        spectral_subtraction(noisy, sr=16000, noise_clip=noisy[:2000]),
        wavelet_denoise(noisy),
    ]
    for out in outs:
        assert out.shape == noisy.shape
        assert out.dtype == np.float32
        _ = snr(clean, out)


def test_appliance_noise_generation() -> None:
    rng = np.random.default_rng(2)
    noise = _make_noise("appliance", 16000, rng)
    assert "appliance" in NOISE_TYPES
    assert noise.shape == (16000,)
    assert noise.dtype == np.float32
    assert np.all(np.isfinite(noise))
