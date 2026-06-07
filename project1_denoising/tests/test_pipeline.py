from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from project1_denoising.algorithms.freq_domain import fft_threshold, spectral_subtraction, wavelet_denoise
from project1_denoising.algorithms.time_domain import moving_average, wiener_filter
from shared.audio_io import load_audio
from shared.metrics import compute_all


def test_end_to_end_small_pipeline(tmp_path: Path) -> None:
    out_dir = tmp_path / "denoise"
    subprocess.run(
        [
            sys.executable,
            "project1_denoising/train/make_dataset.py",
            "--output",
            str(out_dir),
            "--n-train",
            "4",
            "--n-val",
            "1",
            "--n-test",
            "1",
            "--source",
            "synthetic",
            "--duration-s",
            "1.0",
        ],
        check=True,
    )

    noisy_file = next((out_dir / "test").glob("*_noisy.wav"))
    clean_file = Path(str(noisy_file).replace("_noisy.wav", "_clean.wav"))
    meta_file = Path(str(noisy_file).replace("_noisy.wav", "_meta.json"))
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["duration_s"] == 1.0
    noisy, sr = load_audio(noisy_file, target_sr=None)
    clean, _ = load_audio(clean_file, target_sr=sr)

    algos = [
        moving_average(noisy),
        wiener_filter(noisy, sr=sr),
        fft_threshold(noisy, sr=sr),
        spectral_subtraction(noisy, sr=sr, noise_clip=noisy[: min(1600, len(noisy))]),
        wavelet_denoise(noisy),
    ]
    for out in algos:
        assert out.shape == noisy.shape
        metrics = compute_all(clean, out, sr)
        assert isinstance(metrics, dict)
        assert "snr" in metrics
        assert np.isfinite(metrics["snr"])
