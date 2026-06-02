from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project1_denoising.algorithms.dl_demucs import denoise_demucs
from project1_denoising.algorithms.dl_unet1d import UNet1D, denoise_unet1d
from project1_denoising.algorithms.freq_domain import fft_threshold, spectral_subtraction, wavelet_denoise
from project1_denoising.algorithms.time_domain import moving_average, wiener_filter
from shared.audio_io import load_audio
from shared.metrics import compute_all
from shared.visualization import plot_compare_triple


def _load_unet(device: torch.device) -> UNet1D | None:
    ckpt = ROOT / "project1_denoising/checkpoints/unet1d_best.pt"
    if not ckpt.exists():
        return None
    model = UNet1D().to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def evaluate_dataset(test_dir: Path, max_samples: int | None = None) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "project1_denoising/results"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    unet = _load_unet(device)
    files = sorted(test_dir.glob("*_noisy.wav"))
    if max_samples is not None:
        files = files[:max_samples]

    methods: dict[str, Callable[[np.ndarray, int], np.ndarray]] = {
        "moving_average": lambda x, sr: moving_average(x, window=7),
        "wiener": lambda x, sr: wiener_filter(x, sr=sr),
        "fft_threshold": lambda x, sr: fft_threshold(x, sr=sr),
        "spectral_subtraction": lambda x, sr: spectral_subtraction(x, sr=sr, noise_clip=x[: min(1600, len(x))]),
        "wavelet": lambda x, sr: wavelet_denoise(x),
    }
    if unet is not None:
        methods["unet1d"] = lambda x, sr: denoise_unet1d(x, sr=sr, model=unet, device=device)
    methods["demucs"] = lambda x, sr: denoise_demucs(x, sr=sr, device=device)

    rows = []
    vis_count = {k: 0 for k in methods}

    for noisy_file in files:
        clean_file = Path(str(noisy_file).replace("_noisy.wav", "_clean.wav"))
        meta_file = Path(str(noisy_file).replace("_noisy.wav", "_meta.json"))
        noisy, sr = load_audio(noisy_file, target_sr=None)
        clean, _ = load_audio(clean_file, target_sr=sr)
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        item_id = noisy_file.stem.replace("_noisy", "")

        for name, fn in methods.items():
            try:
                enh = fn(noisy, sr)
                metric = compute_all(clean, enh, sr)
            except RuntimeError as exc:
                if name == "demucs" and "DEMUCS unavailable" in str(exc):
                    metric = {"snr": None, "seg_snr": None, "si_sdr": None, "stoi": None, "lsd": None}
                else:
                    raise
                enh = noisy

            row = {
                "id": item_id,
                "algo": name,
                "noise_type": meta.get("noise_type", "unknown"),
                "snr_db": meta.get("snr_db"),
                "snr": metric.get("snr"),
                "seg_snr": metric.get("seg_snr"),
                "si_sdr": metric.get("si_sdr"),
                "stoi": metric.get("stoi"),
                "pesq": metric.get("pesq", "N/A"),
                "lsd": metric.get("lsd"),
            }
            rows.append(row)

            if vis_count[name] < 1:
                fig = plot_compare_triple(noisy, enh, clean, sr, title=f"{name} - {item_id}")
                fig.savefig(fig_dir / f"{name}_{item_id}.png", dpi=150)
                fig.clf()
                vis_count[name] += 1

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "comparison_table.csv", index=False)
    md_path = out_dir / "comparison_table.md"
    try:
        df.to_markdown(md_path, index=False)
    except Exception:
        # Fallback writer without extra optional dependency.
        cols = df.columns.tolist()
        lines = [
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join(["---"] * len(cols)) + " |",
        ]
        for _, row in df.iterrows():
            vals = [str(row[c]) for c in cols]
            lines.append("| " + " | ".join(vals) + " |")
        md_path.write_text("\n".join(lines), encoding="utf-8")
    return df


def main() -> None:
    test_dir = ROOT / "data/processed/denoise/test"
    if not test_dir.exists():
        raise FileNotFoundError(f"Missing test dataset directory: {test_dir}")
    df = evaluate_dataset(test_dir)
    print(f"[evaluate] rows={len(df)} results={ROOT / 'project1_denoising/results/comparison_table.csv'}")


if __name__ == "__main__":
    main()
