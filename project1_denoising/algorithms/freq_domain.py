from __future__ import annotations

import numpy as np
import pywt


def fft_threshold(x: np.ndarray, sr: int, threshold_db: float = -30.0, mode: str = "soft") -> np.ndarray:
    del sr
    X = np.fft.rfft(x.astype(np.float32))
    mag = np.abs(X)
    phase = np.angle(X)
    mag_db = 20 * np.log10(mag + 1e-9)
    th = np.max(mag_db) + threshold_db

    if mode == "hard":
        mask = mag_db >= th
        mag_new = mag * mask
    else:
        mag_new = np.maximum(mag - 10 ** (th / 20), 0.0)

    Y = mag_new * np.exp(1j * phase)
    y = np.fft.irfft(Y, n=len(x))
    return y.astype(np.float32)


def spectral_subtraction(
    x: np.ndarray,
    sr: int,
    noise_clip: np.ndarray | None,
    alpha: float = 2.0,
    beta: float = 0.01,
) -> np.ndarray:
    del sr
    X = np.fft.rfft(x.astype(np.float32))
    mag = np.abs(X)
    phase = np.angle(X)

    if noise_clip is None:
        noise_mag = np.median(mag) * np.ones_like(mag)
    else:
        N = np.fft.rfft(noise_clip.astype(np.float32), n=len(x))
        noise_mag = np.abs(N)

    clean_mag = np.maximum(mag - alpha * noise_mag, beta * noise_mag)
    Y = clean_mag * np.exp(1j * phase)
    return np.fft.irfft(Y, n=len(x)).astype(np.float32)


def wavelet_denoise(x: np.ndarray, wavelet: str = "db8", level: int = 5, mode: str = "soft") -> np.ndarray:
    coeffs = pywt.wavedec(x.astype(np.float32), wavelet=wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745 + 1e-9
    thresh = sigma * np.sqrt(2 * np.log(len(x)))
    new_coeffs = [coeffs[0]]
    new_coeffs.extend(pywt.threshold(c, value=thresh, mode=mode) for c in coeffs[1:])
    y = pywt.waverec(new_coeffs, wavelet=wavelet)
    return y[: len(x)].astype(np.float32)
