from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=5, padding=2),
            nn.BatchNorm1d(c_out),
            nn.GELU(),
            nn.Conv1d(c_out, c_out, kernel_size=5, padding=2),
            nn.BatchNorm1d(c_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet1D(nn.Module):
    def __init__(self, in_channels: int = 1, base: int = 32) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.enc5 = ConvBlock(base * 8, base * 16)
        self.pool = nn.AvgPool1d(2)

        self.up4 = nn.ConvTranspose1d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(base * 16, base * 8)
        self.up3 = nn.ConvTranspose1d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose1d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose1d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)

        self.out = nn.Conv1d(base, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.enc5(self.pool(e4))

        d4 = self.up4(b)
        if d4.shape[-1] != e4.shape[-1]:
            d4 = F.pad(d4, (0, e4.shape[-1] - d4.shape[-1]))
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        if d3.shape[-1] != e3.shape[-1]:
            d3 = F.pad(d3, (0, e3.shape[-1] - d3.shape[-1]))
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        if d2.shape[-1] != e2.shape[-1]:
            d2 = F.pad(d2, (0, e2.shape[-1] - d2.shape[-1]))
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-1] != e1.shape[-1]:
            d1 = F.pad(d1, (0, e1.shape[-1] - d1.shape[-1]))
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.out(d1)


@torch.inference_mode()
def denoise_unet1d(wav: np.ndarray, sr: int, model: UNet1D, device: torch.device) -> np.ndarray:
    del sr
    frame = 16384
    hop = frame // 2
    x = wav.astype(np.float32)
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n = len(x)
    out = np.zeros(n, dtype=np.float32)
    win = np.zeros(n, dtype=np.float32)
    w = np.hanning(frame).astype(np.float32)

    model.eval()
    for st in range(0, n - frame + 1, hop):
        seg = x[st : st + frame]
        t = torch.from_numpy(seg).to(device).view(1, 1, -1)
        y = model(t).squeeze().detach().cpu().numpy().astype(np.float32)
        out[st : st + frame] += y * w
        win[st : st + frame] += w
    win = np.where(win < 1e-6, 1.0, win)
    out = out / win
    return out[: len(wav)].astype(np.float32)
