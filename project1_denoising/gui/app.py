from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
import sys

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project1_denoising.algorithms.dl_unet1d import UNet1D, denoise_unet1d
from project1_denoising.algorithms.freq_domain import fft_threshold, spectral_subtraction, wavelet_denoise
from project1_denoising.algorithms.inpainting import linear_interp_repair, lp_repair, nn_inpaint
from project1_denoising.algorithms.noise_classifier import NOISE_LABELS, NoiseClassifier, predict_noise_type
from project1_denoising.algorithms.time_domain import moving_average, wiener_filter
from project1_denoising.evaluate import evaluate_dataset
from shared.audio_io import load_audio, save_audio
from shared.metrics import compute_all
from shared.visualization import plot_mel, plot_stft, plot_waveform

DEMO_NOISE_TYPES = ["gaussian", "impulse", "environment", "speech_babble", "appliance"]


@st.cache_resource
def load_unet() -> UNet1D | None:
    ckpt = ROOT / "project1_denoising/checkpoints/unet1d_best.pt"
    if not ckpt.exists():
        return None
    model = UNet1D()
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state["model"])
    model.eval()
    return model


@st.cache_resource
def load_noise_clf() -> NoiseClassifier | None:
    ckpt = ROOT / "project1_denoising/checkpoints/noise_classifier_best.pt"
    if not ckpt.exists():
        return None
    model = NoiseClassifier()
    state = torch.load(ckpt, map_location="cpu")
    try:
        model.load_state_dict(state["model"])
    except RuntimeError:
        return None
    model.eval()
    return model


def _dominant_band(wav: np.ndarray, sr: int) -> str:
    spec = np.abs(np.fft.rfft(wav))
    freqs = np.fft.rfftfreq(len(wav), d=1.0 / sr)
    peak = float(freqs[np.argmax(spec)])
    if peak < 300:
        return f"{peak:.1f} Hz (低频主导)"
    if peak < 3000:
        return f"{peak:.1f} Hz (中频主导)"
    return f"{peak:.1f} Hz (高频主导)"


def _algo_run(name: str, wav: np.ndarray, sr: int, unet: UNet1D | None) -> np.ndarray:
    if name == "moving_average":
        return moving_average(wav)
    if name == "wiener":
        return wiener_filter(wav, sr=sr)
    if name == "fft_threshold":
        return fft_threshold(wav, sr=sr)
    if name == "spectral_subtraction":
        return spectral_subtraction(wav, sr=sr, noise_clip=wav[: min(1600, len(wav))])
    if name == "wavelet":
        return wavelet_denoise(wav)
    if name == "unet1d":
        if unet is None:
            return wav
        return denoise_unet1d(wav, sr=sr, model=unet, device=torch.device("cpu"))
    return wav


def _demo_noisy_files(duration: str, noise_type: str) -> list[Path]:
    demo_dir = ROOT / "data/processed/denoise_by_duration" / duration / noise_type
    if not demo_dir.exists():
        return []
    return sorted(demo_dir.glob("*_noisy.wav"))


st.set_page_config(page_title="智能音频降噪系统", layout="wide")
st.title("智能音频降噪系统")

results_dir = ROOT / "project1_denoising/results"
results_dir.mkdir(parents=True, exist_ok=True)
tmp_dir = ROOT / "project1_denoising/results/tmp"
tmp_dir.mkdir(parents=True, exist_ok=True)

tabs = st.tabs(["降噪", "噪声诊断", "音频修复", "MOS 打分", "批量评估"])

wav = None
sr = None
selected_name = "unknown.wav"
st.caption("五类噪声：gaussian / impulse / environment / speech_babble / appliance")
source_mode = st.radio("音频来源", ["示例数据", "上传音频"], horizontal=True)
if source_mode == "上传音频":
    upload = st.file_uploader("上传 wav 音频", type=["wav"])
    if upload is not None:
        tmp_path = tmp_dir / "uploaded.wav"
        tmp_path.write_bytes(upload.getvalue())
        wav, sr = load_audio(tmp_path, target_sr=None)
        selected_name = upload.name
else:
    c_duration, c_noise, c_sample = st.columns([1, 2, 3])
    duration = c_duration.selectbox("时长", ["2s", "30s"])
    noise_type = c_noise.selectbox("噪声类型", DEMO_NOISE_TYPES)
    demo_files = _demo_noisy_files(duration, noise_type)
    if not demo_files:
        c_sample.warning("该组合暂无示例样本。")
    else:
        selected_file = c_sample.selectbox("示例样本", demo_files, format_func=lambda p: p.name)
        wav, sr = load_audio(selected_file, target_sr=None)
        selected_name = selected_file.name
        st.caption(f"当前示例：{selected_file}")

unet = load_unet()
clf = load_noise_clf()

with tabs[0]:
    st.subheader("降噪")
    if wav is None:
        st.info("请先上传 wav。")
    else:
        algos = st.multiselect(
            "选择算法",
            ["moving_average", "wiener", "fft_threshold", "spectral_subtraction", "wavelet", "unet1d"],
            default=["moving_average", "wavelet"],
        )
        results = []
        for name in algos:
            out = _algo_run(name, wav, sr, unet)
            metric = compute_all(wav, out, sr)
            out_file = tmp_dir / f"{name}.wav"
            save_audio(out_file, out, sr)
            st.markdown(f"#### {name}")
            st.audio(str(out_file))
            c1, c2, c3 = st.columns(3)
            fig_w = plot_waveform(out, sr, f"{name} waveform")
            fig_s = plot_stft(out, sr, f"{name} STFT")
            fig_m = plot_mel(out, sr, f"{name} Mel")
            c1.pyplot(fig_w, clear_figure=True)
            c2.pyplot(fig_s, clear_figure=True)
            c3.pyplot(fig_m, clear_figure=True)
            plt.close(fig_w)
            plt.close(fig_s)
            plt.close(fig_m)
            results.append({"algo": name, **metric})
        if results:
            df = pd.DataFrame(results)
            st.dataframe(df)
            st.session_state["last_algo_df"] = df
            st.session_state["last_uploaded_name"] = selected_name

with tabs[1]:
    st.subheader("噪声诊断")
    if wav is None:
        st.info("请先上传 wav。")
    else:
        st.write("主导频段：", _dominant_band(wav, sr))
        if clf is None:
            st.warning("未找到可用噪声分类器模型，或模型类别已更新需重新训练；当前仅展示频段诊断。")
        else:
            label, probs = predict_noise_type(wav, sr, clf, torch.device("cpu"))
            st.write("噪声类型预测：", label)
            st.bar_chart(pd.DataFrame({"label": NOISE_LABELS, "prob": probs}).set_index("label"))
            rec = {
                "gaussian": "wavelet / wiener",
                "impulse": "moving_average / wavelet",
                "environment": "spectral_subtraction / unet1d",
                "speech_babble": "unet1d / spectral_subtraction",
                "appliance": "wiener / spectral_subtraction / fft_threshold",
            }
            st.write("推荐算法：", rec.get(label, "wavelet"))

with tabs[2]:
    st.subheader("音频修复")
    if wav is None:
        st.info("请先上传 wav。")
    else:
        ratio = st.slider("掩码比例", 0.1, 0.3, 0.2, 0.05)
        n = len(wav)
        mask = np.ones(n, dtype=np.float32)
        span = int(n * ratio)
        start = n // 3
        mask[start : start + span] = 0.0
        damaged = wav * mask
        rep1 = linear_interp_repair(damaged, mask)
        rep2 = lp_repair(damaged, mask)
        rep3 = nn_inpaint(damaged, mask, unet if unet is not None else UNet1D(), torch.device("cpu"))
        for name, out in [("damaged", damaged), ("linear", rep1), ("lp", rep2), ("nn", rep3)]:
            p = tmp_dir / f"repair_{name}.wav"
            save_audio(p, out, sr)
            st.markdown(f"#### {name}")
            st.audio(str(p))

with tabs[3]:
    st.subheader("MOS 打分")
    if "last_algo_df" not in st.session_state:
        st.info("先在“降噪”Tab运行至少一个算法。")
    else:
        df = st.session_state["last_algo_df"]
        fname = st.session_state.get("last_uploaded_name", "unknown.wav")
        mos_file = results_dir / "mos_scores.csv"
        rows = []
        for algo in df["algo"].tolist():
            score = st.slider(f"{algo} 评分", 1, 5, 3, key=f"mos_{algo}")
            rows.append({"timestamp": datetime.now().isoformat(), "file": fname, "algo": algo, "score": score})
        if st.button("提交 MOS 评分"):
            mos_df = pd.DataFrame(rows)
            if mos_file.exists():
                mos_df = pd.concat([pd.read_csv(mos_file), mos_df], ignore_index=True)
            mos_df.to_csv(mos_file, index=False)
            st.success(f"已写入 {mos_file}")

with tabs[4]:
    st.subheader("批量评估")
    test_dir = ROOT / "data/processed/denoise/test"
    if st.button("运行批量评估"):
        if not test_dir.exists():
            st.error(f"缺少测试集目录：{test_dir}")
        else:
            df = evaluate_dataset(test_dir, max_samples=100)
            st.dataframe(df)
            pivot = df.pivot_table(index="algo", values=["snr", "si_sdr", "stoi"], aggfunc="mean")
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.imshow(pivot.fillna(0).to_numpy(), aspect="auto")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels(pivot.columns)
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels(pivot.index)
            ax.set_title("指标热力图（均值）")
            st.pyplot(fig)
