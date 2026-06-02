from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from pystoi import stoi

_PESQ_WARNED = False
try:
    from pesq import pesq as _pesq

    _PESQ_AVAILABLE = True
except Exception:
    _PESQ_AVAILABLE = False
    _pesq = None


def _align(clean: np.ndarray, enhanced: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(clean), len(enhanced))
    return clean[:n].astype(np.float32), enhanced[:n].astype(np.float32)


def snr(clean: np.ndarray, enhanced: np.ndarray, eps: float = 1e-9) -> float:
    clean, enhanced = _align(clean, enhanced)
    noise = clean - enhanced
    return float(10.0 * np.log10((np.sum(clean**2) + eps) / (np.sum(noise**2) + eps)))


def seg_snr(clean: np.ndarray, enhanced: np.ndarray, frame_len: int = 512, eps: float = 1e-9) -> float:
    clean, enhanced = _align(clean, enhanced)
    if len(clean) < frame_len:
        return snr(clean, enhanced, eps=eps)

    vals: list[float] = []
    for i in range(0, len(clean) - frame_len + 1, frame_len):
        c = clean[i : i + frame_len]
        e = enhanced[i : i + frame_len]
        v = 10.0 * np.log10((np.sum(c**2) + eps) / (np.sum((c - e) ** 2) + eps))
        vals.append(float(np.clip(v, -10.0, 35.0)))
    return float(np.mean(vals)) if vals else snr(clean, enhanced, eps=eps)


def si_sdr(clean: np.ndarray, enhanced: np.ndarray, eps: float = 1e-9) -> float:
    clean, enhanced = _align(clean, enhanced)
    alpha = float(np.dot(enhanced, clean) / (np.dot(clean, clean) + eps))
    target = alpha * clean
    noise = enhanced - target
    return float(10.0 * np.log10((np.sum(target**2) + eps) / (np.sum(noise**2) + eps)))


def stoi_score(clean: np.ndarray, enhanced: np.ndarray, sr: int) -> float:
    clean, enhanced = _align(clean, enhanced)
    return float(stoi(clean, enhanced, sr, extended=False))


def pesq_score(clean: np.ndarray, enhanced: np.ndarray, sr: int) -> float | None:
    global _PESQ_WARNED
    if not _PESQ_AVAILABLE:
        if not _PESQ_WARNED:
            warnings.warn("PESQ unavailable, returning None.", RuntimeWarning)
            _PESQ_WARNED = True
        return None

    clean, enhanced = _align(clean, enhanced)
    mode = "wb" if sr >= 16000 else "nb"
    return float(_pesq(sr, clean, enhanced, mode))


def lsd(clean: np.ndarray, enhanced: np.ndarray, n_fft: int = 512, hop_length: int = 128, eps: float = 1e-9) -> float:
    clean, enhanced = _align(clean, enhanced)
    clean_spec = np.abs(np.fft.rfft(clean, n=n_fft))
    enh_spec = np.abs(np.fft.rfft(enhanced, n=n_fft))
    clean_log = np.log(clean_spec + eps)
    enh_log = np.log(enh_spec + eps)
    return float(np.sqrt(np.mean((clean_log - enh_log) ** 2)))


def compute_all(clean: np.ndarray, enhanced: np.ndarray, sr: int) -> dict[str, Any]:
    result: dict[str, Any] = {
        "snr": snr(clean, enhanced),
        "seg_snr": seg_snr(clean, enhanced),
        "si_sdr": si_sdr(clean, enhanced),
        "stoi": stoi_score(clean, enhanced, sr),
        "lsd": lsd(clean, enhanced),
    }
    pesq_v = pesq_score(clean, enhanced, sr)
    if pesq_v is not None:
        result["pesq"] = pesq_v
    return result
