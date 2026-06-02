from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    SummaryWriter = None  # type: ignore[misc, assignment]

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project1_denoising.algorithms.dl_unet1d import UNet1D
from shared.audio_io import load_audio
from shared.gpu_utils import select_device
from shared.metrics import si_sdr


class NoiseDataset(Dataset):
    def __init__(self, split_dir: Path, crop_len: int = 16384) -> None:
        self.split_dir = split_dir
        self.crop_len = crop_len
        self.noisy = sorted(split_dir.glob("*_noisy.wav"))
        self.clean = [Path(str(p).replace("_noisy.wav", "_clean.wav")) for p in self.noisy]
        self.rng = np.random.default_rng(123)

    def __len__(self) -> int:
        return len(self.noisy)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        noisy, _ = load_audio(self.noisy[idx], target_sr=16000)
        clean, _ = load_audio(self.clean[idx], target_sr=16000)
        n = min(len(noisy), len(clean))
        noisy, clean = noisy[:n], clean[:n]
        if n < self.crop_len:
            pad = self.crop_len - n
            noisy = np.pad(noisy, (0, pad))
            clean = np.pad(clean, (0, pad))
        else:
            st = int(self.rng.integers(0, n - self.crop_len + 1))
            noisy = noisy[st : st + self.crop_len]
            clean = clean[st : st + self.crop_len]
        return torch.from_numpy(noisy).unsqueeze(0), torch.from_numpy(clean).unsqueeze(0)


def stft_mag(x: torch.Tensor, n_fft: int = 512, hop: int = 128) -> torch.Tensor:
    spec = torch.stft(x.squeeze(1), n_fft=n_fft, hop_length=hop, return_complex=True)
    return torch.abs(spec)


def evaluate_si_sdr(model: UNet1D, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    vals: list[float] = []
    with torch.inference_mode():
        for noisy, clean in loader:
            noisy = noisy.to(device)
            clean = clean.to(device)
            pred = model(noisy)
            for i in range(pred.shape[0]):
                vals.append(
                    si_sdr(
                        clean[i, 0].detach().cpu().numpy(),
                        pred[i, 0].detach().cpu().numpy(),
                    ),
                )
    return float(np.mean(vals)) if vals else -999.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train UNet1D denoiser.")
    parser.add_argument("--data-root", type=str, default="data/processed/denoise")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpu-fraction", type=float, default=0.7)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    ckpt_dir = ROOT / "project1_denoising/checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer = (
        SummaryWriter(log_dir=str(ROOT / "project1_denoising/runs/unet1d"))
        if SummaryWriter is not None
        else None
    )

    device = select_device(args.gpu_fraction)
    train_ds = NoiseDataset(data_root / "train")
    val_ds = NoiseDataset(data_root / "val")

    batch_size = args.batch_size
    while True:
        try:
            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
            )
            # smoke one batch
            _ = next(iter(train_loader))
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and batch_size > 1:
                batch_size //= 2
                print(f"[train_unet1d] OOM fallback batch_size={batch_size}")
                continue
            raise

    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)
    model = UNet1D().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best = -999.0
    bad_epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for noisy, clean in train_loader:
            noisy = noisy.to(device)
            clean = clean.to(device)
            pred = model(noisy)
            l_time = F.l1_loss(pred, clean)
            l_spec = F.mse_loss(stft_mag(pred), stft_mag(clean))
            loss = l_time + 0.1 * l_spec
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()

        val_score = evaluate_si_sdr(model, val_loader, device)
        if writer is not None:
            writer.add_scalar("loss/train", float(np.mean(losses)), epoch)
            writer.add_scalar("metric/val_si_sdr", val_score, epoch)
            writer.add_scalar("lr", float(optimizer.param_groups[0]["lr"]), epoch)

        torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt_dir / "unet1d_last.pt")
        if val_score > best:
            best = val_score
            bad_epochs = 0
            torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt_dir / "unet1d_best.pt")
        else:
            bad_epochs += 1
        print(f"[train_unet1d] epoch={epoch} loss={np.mean(losses):.4f} val_si_sdr={val_score:.3f}")

        if bad_epochs >= args.patience:
            print(f"[train_unet1d] early stop: patience={args.patience}")
            break

    (ROOT / "project1_denoising/checkpoints/unet1d_train_meta.json").write_text(
        json.dumps({"best_val_si_sdr": best, "epochs": epoch}, indent=2),
        encoding="utf-8",
    )
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
