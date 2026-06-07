from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa

NOISE_LABELS = ["gaussian", "impulse", "environment", "speech_babble", "appliance"]


def extract_features(wav: np.ndarray, sr: int, n_mfcc: int = 64) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=n_mfcc)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    feat = np.concatenate([mfcc, d1, d2], axis=0).astype(np.float32)
    return feat


class NoiseClassifier(nn.Module):
    def __init__(self, in_channels: int = 64 * 3, num_classes: int = len(NOISE_LABELS)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x).squeeze(-1)
        return self.fc(h)


@torch.inference_mode()
def predict_noise_type(
    wav: np.ndarray,
    sr: int,
    model: NoiseClassifier,
    device: torch.device,
) -> tuple[str, np.ndarray]:
    model.eval()
    feat = extract_features(wav, sr)
    x = torch.from_numpy(feat).unsqueeze(0).to(device)
    logits = model(x)
    probs = F.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
    idx = int(np.argmax(probs))
    return NOISE_LABELS[idx], probs.astype(np.float32)
