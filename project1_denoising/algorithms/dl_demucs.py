from __future__ import annotations

import warnings

import librosa
import numpy as np
import torch
import torchaudio


_DEMUCS_MODEL: torch.nn.Module | None = None
_DEMUCS_SR = 44100


def _load_demucs(device: torch.device) -> torch.nn.Module:
    global _DEMUCS_MODEL
    if _DEMUCS_MODEL is not None:
        return _DEMUCS_MODEL
    try:
        bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB
        model = bundle.get_model()
        model.to(device)
        model.eval()
        _DEMUCS_MODEL = model
        return model
    except Exception as exc:
        raise RuntimeError("DEMUCS unavailable") from exc


@torch.inference_mode()
def denoise_demucs(wav: np.ndarray, sr: int, device: torch.device) -> np.ndarray:
    """
    Run DEMUCS-based denoising fallback.

    The MUSDB bundle is source-separation oriented. We approximate denoising by
    selecting the 'vocals' stem and resampling back to input sample rate.
    """
    model = _load_demucs(device)

    x = wav.astype(np.float32)
    if sr != _DEMUCS_SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=_DEMUCS_SR)
    tensor = torch.from_numpy(x).to(device).unsqueeze(0).unsqueeze(0)
    tensor = tensor.repeat(1, 2, 1)  # DEMUCS expects stereo
    try:
        sources = model(tensor)  # [B, src, C, T]
        # MUSDB order: drums, bass, other, vocals. Keep vocals as clean proxy.
        vocals = sources[:, 3, :, :].mean(dim=1).squeeze(0).detach().cpu().numpy()
    except Exception as exc:  # pragma: no cover
        warnings.warn(f"DEMUCS inference failed, fallback to input: {exc}")
        vocals = x
    if sr != _DEMUCS_SR:
        vocals = librosa.resample(vocals, orig_sr=_DEMUCS_SR, target_sr=sr)
    return vocals[: len(wav)].astype(np.float32)
