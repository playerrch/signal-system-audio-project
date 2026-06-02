from __future__ import annotations

import numpy as np
import torch

from project1_denoising.algorithms.dl_unet1d import UNet1D, denoise_unet1d


def linear_interp_repair(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    y = x.copy().astype(np.float32)
    idx = np.arange(len(x))
    known = mask > 0.5
    if np.sum(known) < 2:
        return y
    y[~known] = np.interp(idx[~known], idx[known], y[known]).astype(np.float32)
    return y


def lp_repair(x: np.ndarray, mask: np.ndarray, order: int = 12) -> np.ndarray:
    y = linear_interp_repair(x, mask)
    if order < 2:
        return y
    # Lightweight LP-style smoothing as stable fallback.
    kernel = np.ones(order, dtype=np.float32) / order
    smooth = np.convolve(y, kernel, mode="same").astype(np.float32)
    return np.where(mask > 0.5, y, smooth).astype(np.float32)


@torch.inference_mode()
def nn_inpaint(x: np.ndarray, mask: np.ndarray, model: UNet1D, device: torch.device) -> np.ndarray:
    masked = (x.astype(np.float32) * mask.astype(np.float32)).astype(np.float32)
    pred = denoise_unet1d(masked, sr=16000, model=model, device=device)
    out = x.astype(np.float32).copy()
    out[mask < 0.5] = pred[mask < 0.5]
    return out.astype(np.float32)
