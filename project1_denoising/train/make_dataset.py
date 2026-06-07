from __future__ import annotations

import argparse
import io
import json
import tarfile
import zipfile
from pathlib import Path
import sys

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.audio_io import normalize, pad_or_trim, save_audio

SR = 16000
NOISE_TYPES = ["gaussian", "impulse", "environment", "speech_babble", "appliance"]
SNR_CHOICES = [0, 5, 10]
LIBRISPEECH_CANDIDATES = (
    "librispeech_train_clean_100_v2.tar.gz",
    "librispeech_train_clean_100.tar.gz",
)
ESC50_CANDIDATE = "esc50_master.zip"


def _sine_voice(duration_s: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    freqs = rng.choice([120, 180, 220, 260, 320], size=3, replace=False)
    wav = sum((0.35 / (i + 1)) * np.sin(2 * np.pi * f * t) for i, f in enumerate(freqs))
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 1.5 * t + rng.uniform(0, np.pi))
    return normalize((wav * env).astype(np.float32))


def _make_noise(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "gaussian":
        return rng.standard_normal(n).astype(np.float32)
    if kind == "impulse":
        x = np.zeros(n, dtype=np.float32)
        idx = rng.choice(n, size=max(1, n // 200), replace=False)
        x[idx] = rng.choice([-1.0, 1.0], size=len(idx)).astype(np.float32)
        return x
    if kind == "environment":
        base = rng.standard_normal(n).astype(np.float32)
        kernel = np.ones(64, dtype=np.float32) / 64
        return np.convolve(base, kernel, mode="same").astype(np.float32)
    if kind == "speech_babble":
        a = rng.standard_normal(n).astype(np.float32)
        b = np.roll(a, rng.integers(300, 2000))
        return (0.6 * a + 0.4 * b).astype(np.float32)
    if kind == "appliance":
        t = np.arange(n, dtype=np.float32) / SR
        hum_freq = float(rng.choice([50, 60, 100, 120]))
        hum = 0.55 * np.sin(2 * np.pi * hum_freq * t)
        harmonic = 0.25 * np.sin(2 * np.pi * hum_freq * 2 * t + rng.uniform(0, np.pi))
        motor = 0.15 * np.sin(2 * np.pi * rng.uniform(180, 420) * t + rng.uniform(0, np.pi))
        jitter = 0.05 * rng.standard_normal(n)
        return (hum + harmonic + motor + jitter).astype(np.float32)
    raise ValueError(f"Unsupported noise type: {kind}")


def _mix_snr(clean: np.ndarray, noise: np.ndarray, snr_db: int, eps: float = 1e-9) -> np.ndarray:
    clean_pow = np.mean(clean**2) + eps
    noise_pow = np.mean(noise**2) + eps
    scale = np.sqrt(clean_pow / (noise_pow * 10 ** (snr_db / 10)))
    return normalize(clean + noise * scale)


def _build_mask(n: int, rng: np.random.Generator) -> np.ndarray:
    mask = np.ones(n, dtype=np.float32)
    span = int(n * rng.uniform(0.1, 0.3))
    start = int(rng.integers(0, max(1, n - span)))
    mask[start : start + span] = 0.0
    return mask


def _write_one(
    split_dir: Path,
    item_id: str,
    clean: np.ndarray,
    noisy: np.ndarray,
    meta: dict,
    mask: np.ndarray | None = None,
) -> None:
    save_audio(split_dir / f"{item_id}_clean.wav", clean, SR)
    save_audio(split_dir / f"{item_id}_noisy.wav", noisy, SR)
    (split_dir / f"{item_id}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if mask is not None:
        np.save(split_dir / f"{item_id}_mask.npy", mask)


def find_librispeech_archive(raw_dir: Path) -> Path | None:
    speech_dir = raw_dir / "speech"
    for name in LIBRISPEECH_CANDIDATES:
        candidate = speech_dir / name
        if candidate.exists() and candidate.stat().st_size > 1_000_000_000:
            return candidate
    return None


def find_esc50_archive(raw_dir: Path) -> Path | None:
    candidate = raw_dir / "noise" / ESC50_CANDIDATE
    if candidate.exists() and candidate.stat().st_size > 10_000_000:
        return candidate
    return None


def resolve_source_mode(raw_dir: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    if find_librispeech_archive(raw_dir) is not None and find_esc50_archive(raw_dir) is not None:
        return "raw"
    return "synthetic"


def _load_flac_member(tar_path: Path, member_name: str) -> np.ndarray:
    with tarfile.open(tar_path, "r:gz") as archive:
        extracted = archive.extractfile(member_name)
        if extracted is None:
            raise RuntimeError(f"Failed to read tar member: {member_name}")
        with extracted:
            data = extracted.read()
    wav, _ = librosa.load(io.BytesIO(data), sr=SR, mono=True)
    return normalize(wav.astype(np.float32))


def _load_zip_audio(zip_path: Path, member_name: str) -> np.ndarray:
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(member_name) as handle:
            data = handle.read()
    wav, _ = librosa.load(io.BytesIO(data), sr=SR, mono=True)
    return normalize(wav.astype(np.float32))


def _index_path(raw_dir: Path, name: str) -> Path:
    return raw_dir / "_index" / name


def _load_or_build_index(raw_dir: Path, key: str, builder) -> list[str]:
    index_file = _index_path(raw_dir, key)
    if index_file.exists():
        return json.loads(index_file.read_text(encoding="utf-8"))
    entries = builder()
    index_file.parent.mkdir(parents=True, exist_ok=True)
    index_file.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    return entries


def _librispeech_flac_index(tar_path: Path, raw_dir: Path) -> list[str]:
    def builder() -> list[str]:
        with tarfile.open(tar_path, "r:gz") as archive:
            return [member.name for member in archive.getmembers() if member.name.endswith(".flac") and member.isfile()]

    return _load_or_build_index(raw_dir, "librispeech_flacs.json", builder)


def _esc50_wav_index(zip_path: Path, raw_dir: Path) -> list[str]:
    def builder() -> list[str]:
        with zipfile.ZipFile(zip_path) as archive:
            return [name for name in archive.namelist() if name.endswith(".wav") and not name.endswith("/")]

    return _load_or_build_index(raw_dir, "esc50_wavs.json", builder)


def _random_segment(wav: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    if wav.shape[0] <= target_len:
        return pad_or_trim(wav, target_len)
    start = int(rng.integers(0, wav.shape[0] - target_len + 1))
    return wav[start : start + target_len].astype(np.float32)


def _sample_clean_from_raw(
    tar_path: Path,
    flac_members: list[str],
    target_len: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    member = flac_members[int(rng.integers(len(flac_members)))]
    wav = _load_flac_member(tar_path, member)
    return _random_segment(wav, target_len, rng), member


def _sample_environment_noise_from_raw(
    zip_path: Path,
    wav_members: list[str],
    target_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    member = wav_members[int(rng.integers(len(wav_members)))]
    wav = _load_zip_audio(zip_path, member)
    return _random_segment(wav, target_len, rng)


def make_split_synthetic(split_dir: Path, count: int, rng: np.random.Generator, duration_s: float) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        item_id = f"{split_dir.name}_{i:04d}"
        clean = _sine_voice(duration_s, SR, rng)
        noise_type = str(rng.choice(NOISE_TYPES))
        noise = _make_noise(noise_type, len(clean), rng)
        snr_db = int(rng.choice(SNR_CHOICES))
        noisy = _mix_snr(clean, noise, snr_db)

        mask = None
        has_mask = rng.uniform() < 0.3
        if has_mask:
            mask = _build_mask(len(clean), rng)
            noisy = noisy * mask

        meta = {
            "id": item_id,
            "sample_rate": SR,
            "duration_s": round(float(len(clean) / SR), 3),
            "noise_type": noise_type,
            "snr_db": snr_db,
            "has_mask": has_mask,
            "source": "synthetic",
        }
        _write_one(split_dir, item_id, clean, noisy, meta, mask=mask)


def make_split_raw(
    split_dir: Path,
    count: int,
    rng: np.random.Generator,
    tar_path: Path,
    zip_path: Path,
    raw_dir: Path,
    duration_s: float,
) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    flac_members = _librispeech_flac_index(tar_path, raw_dir)
    wav_members = _esc50_wav_index(zip_path, raw_dir)
    if not flac_members:
        raise RuntimeError(f"No FLAC files indexed from {tar_path}")
    if not wav_members:
        raise RuntimeError(f"No WAV files indexed from {zip_path}")

    for i in range(count):
        item_id = f"{split_dir.name}_{i:04d}"
        target_len = int(round(SR * duration_s))
        clean, speech_source = _sample_clean_from_raw(tar_path, flac_members, target_len, rng)
        noise_type = str(rng.choice(NOISE_TYPES))
        if noise_type == "environment":
            noise = _sample_environment_noise_from_raw(zip_path, wav_members, target_len, rng)
            noise_source = "esc50"
        else:
            noise = _make_noise(noise_type, target_len, rng)
            noise_source = "synthetic"
        snr_db = int(rng.choice(SNR_CHOICES))
        noisy = _mix_snr(clean, noise, snr_db)

        mask = None
        has_mask = rng.uniform() < 0.3
        if has_mask:
            mask = _build_mask(target_len, rng)
            noisy = noisy * mask

        meta = {
            "id": item_id,
            "sample_rate": SR,
            "duration_s": round(float(len(clean) / SR), 3),
            "noise_type": noise_type,
            "snr_db": snr_db,
            "has_mask": has_mask,
            "source": "raw",
            "speech_source": speech_source,
            "noise_source": noise_source,
        }
        _write_one(split_dir, item_id, clean, noisy, meta, mask=mask)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create noisy-clean dataset pairs for denoising.")
    parser.add_argument("--output", type=str, default="data/processed/denoise")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument(
        "--source",
        type=str,
        choices=["auto", "raw", "synthetic"],
        default="auto",
        help="Use real archives in raw-dir, synthetic fallback, or auto-detect.",
    )
    parser.add_argument("--n-train", type=int, default=800)
    parser.add_argument("--n-val", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument("--duration-s", type=float, default=30.0, help="Duration of each generated audio item in seconds.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.output)
    raw_dir = Path(args.raw_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    source_mode = resolve_source_mode(raw_dir, args.source)

    if source_mode == "raw":
        tar_path = find_librispeech_archive(raw_dir)
        zip_path = find_esc50_archive(raw_dir)
        if tar_path is None or zip_path is None:
            raise RuntimeError(
                "Raw source requested but archives are missing. "
                f"expected LibriSpeech under {raw_dir / 'speech'} and ESC-50 under {raw_dir / 'noise'}",
            )
        make_fn = lambda split_dir, count: make_split_raw(
            split_dir,
            count,
            rng,
            tar_path,
            zip_path,
            raw_dir,
            args.duration_s,
        )
    else:
        make_fn = lambda split_dir, count: make_split_synthetic(split_dir, count, rng, args.duration_s)

    make_fn(out / "train", args.n_train)
    make_fn(out / "val", args.n_val)
    make_fn(out / "test", args.n_test)
    print(
        f"[make_dataset] done output={out}, source={source_mode}, "
        f"train={args.n_train}, val={args.n_val}, test={args.n_test}, "
        f"duration_s={args.duration_s}, sr={SR}",
    )


if __name__ == "__main__":
    main()
