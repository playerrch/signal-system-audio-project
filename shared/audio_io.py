from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_audio(path: str | Path, target_sr: int | None = None, mono: bool = True) -> tuple[np.ndarray, int]:
    """
    Load an audio file.

    Args:
        path: Audio file path.
        target_sr: Optional target sample rate.
        mono: Whether to fold channels into mono.

    Returns:
        Tuple of (waveform, sample_rate).
    """
    wav, sr = librosa.load(str(path), sr=target_sr, mono=mono)
    return wav.astype(np.float32), sr


def save_audio(path: str | Path, wav: np.ndarray, sr: int) -> None:
    """
    Save waveform to disk.

    Args:
        path: Output file path.
        wav: Waveform array.
        sr: Sample rate.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav, sr)


def resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """
    Resample waveform from original sample rate to target sample rate.
    """
    if orig_sr == target_sr:
        return wav.astype(np.float32)
    return librosa.resample(y=wav.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def normalize(wav: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """
    Peak normalize waveform into [-1, 1].
    """
    peak = np.max(np.abs(wav)) + eps
    return (wav / peak).astype(np.float32)


def pad_or_trim(wav: np.ndarray, target_len: int) -> np.ndarray:
    """
    Pad with zeros or trim to fixed length.
    """
    cur = wav.shape[0]
    if cur == target_len:
        return wav.astype(np.float32)
    if cur > target_len:
        return wav[:target_len].astype(np.float32)
    padded = np.zeros(target_len, dtype=np.float32)
    padded[:cur] = wav.astype(np.float32)
    return padded
