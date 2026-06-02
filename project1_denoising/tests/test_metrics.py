from __future__ import annotations

import numpy as np

from shared.metrics import si_sdr, snr, stoi_score


def test_snr_close_to_expected_value() -> None:
    rng = np.random.default_rng(42)
    clean = rng.standard_normal(16000).astype(np.float32)
    target_snr_db = 10.0
    noise = rng.standard_normal(16000).astype(np.float32)
    scale = np.sqrt(np.mean(clean**2) / (10 ** (target_snr_db / 10) * np.mean(noise**2)))
    noisy = clean + noise * scale

    measured = snr(clean, noisy)
    assert abs(measured - target_snr_db) < 0.5


def test_stoi_in_range() -> None:
    rng = np.random.default_rng(0)
    clean = rng.standard_normal(16000).astype(np.float32)
    enhanced = (clean + 0.01 * rng.standard_normal(16000)).astype(np.float32)
    value = stoi_score(clean, enhanced, sr=16000)
    assert 0.0 <= value <= 1.0


def test_si_sdr_consistent_with_snr_simple_case() -> None:
    rng = np.random.default_rng(7)
    clean = rng.standard_normal(16000).astype(np.float32)
    enhanced = (clean + 0.05 * rng.standard_normal(16000)).astype(np.float32)
    a = snr(clean, enhanced)
    b = si_sdr(clean, enhanced)
    assert abs(a - b) < 2.0
