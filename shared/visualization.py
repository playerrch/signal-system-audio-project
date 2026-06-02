from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False


def plot_waveform(wav: np.ndarray, sr: int, title: str = "Waveform") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 3))
    t = np.arange(len(wav)) / sr
    ax.plot(t, wav, linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_stft(wav: np.ndarray, sr: int, title: str = "STFT") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 3))
    spec = librosa.amplitude_to_db(np.abs(librosa.stft(wav, n_fft=512, hop_length=128)), ref=np.max)
    times = librosa.times_like(spec, sr=sr, hop_length=128)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
    mesh = ax.pcolormesh(times, freqs, spec, shading="auto", cmap="magma")
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Hz")
    cbar = fig.colorbar(mesh, ax=ax, format="%+2.0f dB")
    cbar.ax.set_ylabel("dB")
    fig.tight_layout()
    return fig


def plot_mel(wav: np.ndarray, sr: int, title: str = "Mel Spectrogram") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 3))
    mel = librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=512, hop_length=128, n_mels=80)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    times = librosa.times_like(mel_db, sr=sr, hop_length=128)
    freqs = librosa.mel_frequencies(n_mels=mel_db.shape[0], fmin=0.0, fmax=sr / 2.0)
    mesh = ax.pcolormesh(times, freqs, mel_db, shading="auto", cmap="magma")
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mel freq (Hz)")
    cbar = fig.colorbar(mesh, ax=ax, format="%+2.0f dB")
    cbar.ax.set_ylabel("dB")
    fig.tight_layout()
    return fig


def plot_compare_triple(noisy: np.ndarray, enhanced: np.ndarray, clean: np.ndarray, sr: int, title: str = "Compare") -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    waves = [noisy, enhanced, clean]
    names = ["Noisy", "Enhanced", "Clean"]
    for ax, wav, name in zip(axes, waves, names):
        t = np.arange(len(wav)) / sr
        ax.plot(t, wav, linewidth=0.8)
        ax.set_title(name)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amp")
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    return fig
