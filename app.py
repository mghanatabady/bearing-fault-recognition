"""Streamlit demo for bearing-fault inference.

Run with: streamlit run app.py
The app performs inference only; it never trains or modifies project data.
"""

import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from scipy.io import loadmat
from scipy.signal import resample_poly, stft

from models.cnn import SpectrogramCNN, WaveformCNN
from models.transfer import ResNet18Transfer
from preprocess import NOVERLAP, NPERSEG, TARGET_HZ, WINDOW, log_stft

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
CHECKPOINTS = ROOT / "checkpoints"
CLASSES = ["Normal", "Inner-race fault", "Ball fault", "Outer-race fault"]


def signal_from_mat(raw, key):
    value = np.asarray(raw[key]).squeeze()
    if value.ndim != 1 or not np.issubdtype(value.dtype, np.number):
        raise ValueError(f"{key} is not a one-dimensional numeric signal")
    return value.astype(np.float32)


def load_normalization():
    path = PROCESSED / "normalization.json"
    if not path.exists():
        return {"waveform": {"mean": 0.0, "std": 1.0}, "spectrogram": {"mean": 0.0, "std": 1.0}}
    values = json.loads(path.read_text(encoding="utf-8"))
    # Use a documented refit normalization from the training pipeline for demonstration inference.
    return values["test_0hp/refit"]


def prepare(signal, sample_rate, stats):
    if sample_rate == 48000:
        signal = resample_poly(signal, up=1, down=4).astype(np.float32)
    if sample_rate not in (12000, 48000):
        raise ValueError("Sampling rate must be 12,000 or 48,000 Hz")
    if len(signal) < WINDOW:
        raise ValueError(f"The signal must contain at least {WINDOW} samples")
    windows = np.lib.stride_tricks.sliding_window_view(signal, WINDOW)[::1024].copy()
    specs = log_stft(windows)
    waves = (windows - np.float32(stats["waveform"]["mean"])) / np.float32(stats["waveform"]["std"])
    specs = (specs - np.float32(stats["spectrogram"]["mean"])) / np.float32(stats["spectrogram"]["std"])
    return waves.astype(np.float32), specs.astype(np.float32)


def make_model(name):
    if name == "1D CNN":
        return WaveformCNN()
    if name == "2D CNN":
        return SpectrogramCNN()
    return ResNet18Transfer(pretrained=False)


def read_checkpoint(model, uploaded, use_bundled):
    if uploaded is None and not use_bundled:
        return False
    if uploaded is None:
        path = CHECKPOINTS / "cnn_2d.pt"
        if not path.exists():
            return False
        checkpoint = torch.load(path, map_location="cpu")
    else:
        checkpoint = torch.load(io.BytesIO(uploaded.getvalue()), map_location="cpu")
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    return True


def plot_signal(signal, sample_rate):
    figure, axis = plt.subplots(figsize=(10, 2.8))
    axis.plot(np.arange(len(signal)) / sample_rate, signal, linewidth=0.7, color="#257de0")
    axis.set(xlabel="Time (seconds)", ylabel="Amplitude", title="Uploaded vibration signal")
    figure.tight_layout()
    return figure


def plot_spectrogram(spec):
    figure, axis = plt.subplots(figsize=(10, 3.2))
    image = axis.imshow(spec, origin="lower", aspect="auto", cmap="magma")
    axis.set(xlabel="Time frame", ylabel="Frequency bin", title="Log-magnitude spectrogram")
    figure.colorbar(image, ax=axis, label="Log magnitude")
    figure.tight_layout()
    return figure


st.set_page_config(page_title="Bearing Fault Recognition", page_icon="⚙️", layout="wide")
st.title("Bearing Fault Recognition")
st.caption("CNN-based research prototype for CWRU vibration signals")
st.info("Upload a CWRU .mat file and a compatible trained checkpoint. This demo performs inference only and is not a certified diagnostic tool.")

with st.sidebar:
    st.header("Prediction settings")
    model_name = st.selectbox("Model", ["1D CNN", "2D CNN", "ResNet-18"])
    sample_rate = st.selectbox("Original sampling rate", [12000, 48000], format_func=lambda x: f"{x:,} Hz")
    checkpoint = st.file_uploader("Optional model checkpoint (.pt/.pth)", type=["pt", "pth"])

uploaded = st.file_uploader("Upload vibration data (.mat)", type=["mat"])
if uploaded is None:
    st.warning("Upload a .mat file to begin.")
    st.stop()

try:
    raw = loadmat(io.BytesIO(uploaded.getvalue()))
    candidates = [key for key, value in raw.items() if not key.startswith("_") and np.asarray(value).squeeze().ndim == 1]
    if not candidates:
        raise ValueError("No one-dimensional numeric signal was found in the MAT file")
    key = st.selectbox("Signal variable", candidates)
    signal = signal_from_mat(raw, key)
    waves, specs = prepare(signal, sample_rate, load_normalization())
except Exception as error:
    st.error(f"Could not prepare the file: {error}")
    st.stop()

st.pyplot(plot_signal(signal, sample_rate), clear_figure=True)
st.caption(f"Variable: `{key}` · Samples: {len(signal):,} · Windows: {len(waves):,}")
st.pyplot(plot_spectrogram(specs[0]), clear_figure=True)

use_bundled = checkpoint is None and model_name == "2D CNN" and (CHECKPOINTS / "cnn_2d.pt").exists()
if checkpoint is None and not use_bundled:
    st.warning("Upload a compatible checkpoint to generate a prediction.")
elif use_bundled:
    st.caption("Using the bundled 2D CNN checkpoint. Upload another checkpoint to override it.")
    st.stop()

try:
    model = make_model(model_name)
    read_checkpoint(model, checkpoint, use_bundled)
    model.eval()
    features = torch.from_numpy(waves[:, None, :] if model_name == "1D CNN" else specs[:, None, :, :])
    with torch.no_grad():
        logits = model(features)
        probabilities = torch.softmax(logits, dim=1).mean(dim=0).numpy()
    prediction = int(probabilities.argmax())
    st.subheader(f"Prediction: {CLASSES[prediction]}")
    st.metric("Confidence", f"{probabilities[prediction] * 100:.1f}%")
    st.bar_chart({name: float(value) for name, value in zip(CLASSES, probabilities)})
except Exception as error:
    st.error(f"Could not load the checkpoint or run inference: {error}")
