from __future__ import annotations

import json
import subprocess
from pathlib import Path
import sys


def test_dataset_generation_structure(tmp_path: Path) -> None:
    out_dir = tmp_path / "denoise"
    cmd = [
        sys.executable,
        "project1_denoising/train/make_dataset.py",
        "--output",
        str(out_dir),
        "--n-train",
        "6",
        "--n-val",
        "2",
        "--n-test",
        "2",
        "--source",
        "synthetic",
    ]
    subprocess.run(cmd, check=True)

    for split, expected in [("train", 6), ("val", 2), ("test", 2)]:
        split_dir = out_dir / split
        clean = sorted(split_dir.glob("*_clean.wav"))
        noisy = sorted(split_dir.glob("*_noisy.wav"))
        meta = sorted(split_dir.glob("*_meta.json"))
        assert len(clean) == expected
        assert len(noisy) == expected
        assert len(meta) == expected
        with meta[0].open("r", encoding="utf-8") as f:
            one = json.load(f)
        assert "noise_type" in one
        assert "snr_db" in one
