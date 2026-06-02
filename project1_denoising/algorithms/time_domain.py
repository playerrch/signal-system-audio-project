from __future__ import annotations

import numpy as np
from scipy.signal import wiener


def moving_average(x: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1:
        return x.astype(np.float32)
    kernel = np.ones(window, dtype=np.float32) / window
    y = np.convolve(x.astype(np.float32), kernel, mode="same")
    return y.astype(np.float32)


def wiener_filter(
    x: np.ndarray,
    sr: int,
    noise_clip: np.ndarray | None = None,
    frame_len: int = 512,
) -> np.ndarray:
    del sr, noise_clip, frame_len
    y = wiener(x.astype(np.float32))
    return y.astype(np.float32)
