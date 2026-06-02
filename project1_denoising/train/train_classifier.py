from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project1_denoising.algorithms.noise_classifier import NOISE_LABELS, NoiseClassifier, extract_features
from shared.audio_io import load_audio
from shared.gpu_utils import select_device


LABEL_TO_ID = {name: i for i, name in enumerate(NOISE_LABELS)}


class NoiseTypeDataset(Dataset):
    def __init__(self, split_dir: Path) -> None:
        self.meta_files = sorted(split_dir.glob("*_meta.json"))
        self.noisy_files = [Path(str(m).replace("_meta.json", "_noisy.wav")) for m in self.meta_files]

    def __len__(self) -> int:
        return len(self.meta_files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        meta = json.loads(self.meta_files[idx].read_text(encoding="utf-8"))
        wav, sr = load_audio(self.noisy_files[idx], target_sr=16000)
        feat = extract_features(wav, sr)
        label = LABEL_TO_ID.get(meta.get("noise_type", "gaussian"), 0)
        return torch.from_numpy(feat), torch.tensor(label, dtype=torch.long)


def collate(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = zip(*batch)
    max_t = max(x.shape[-1] for x in xs)
    padded = []
    for x in xs:
        if x.shape[-1] < max_t:
            x = torch.nn.functional.pad(x, (0, max_t - x.shape[-1]))
        padded.append(x)
    return torch.stack(padded, dim=0), torch.stack(list(ys), dim=0)


def evaluate_acc(model: NoiseClassifier, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0
    ok = 0
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x).argmax(dim=1)
            total += y.numel()
            ok += int((pred == y).sum().item())
    return ok / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train noise type classifier.")
    parser.add_argument("--data-root", type=str, default="data/processed/denoise")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gpu-fraction", type=float, default=0.7)
    args = parser.parse_args()

    device = select_device(args.gpu_fraction)
    data_root = Path(args.data_root)
    train_ds = NoiseTypeDataset(data_root / "train")
    val_ds = NoiseTypeDataset(data_root / "val")
    test_ds = NoiseTypeDataset(data_root / "test")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)

    model = NoiseClassifier().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = torch.nn.CrossEntropyLoss()

    best_val = -1.0
    ckpt_dir = ROOT / "project1_denoising/checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = crit(logits, y)
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(float(loss.item()))
        val_acc = evaluate_acc(model, val_loader, device)
        if val_acc > best_val:
            best_val = val_acc
            torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt_dir / "noise_classifier_best.pt")
        print(f"[train_classifier] epoch={epoch} loss={np.mean(losses):.4f} val_acc={val_acc:.3f}")

    test_acc = evaluate_acc(model, test_loader, device)
    (ROOT / "project1_denoising/checkpoints/noise_classifier_meta.json").write_text(
        json.dumps({"best_val_acc": best_val, "test_acc": test_acc}, indent=2),
        encoding="utf-8",
    )
    print(f"[train_classifier] final_test_acc={test_acc:.3f}")


if __name__ == "__main__":
    main()
