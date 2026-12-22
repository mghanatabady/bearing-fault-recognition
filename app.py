"""Streamlit research dashboard for CWRU bearing-fault recognition."""

import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from scipy.io import loadmat
from scipy.signal import resample_poly

from models.cnn import SpectrogramCNN
from preprocess import WINDOW, log_stft

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"
SAMPLES = ROOT / "sample_data"
CLASSES = ["Normal", "Inner-race fault", "Ball fault", "Outer-race fault"]
MODEL_FILES = {"2D CNN": CHECKPOINTS / "cnn_2d.pt"}
# Mean and standard deviation of the windows this checkpoint was trained on.
# The model needs exactly these values. Without them it calls every recording a ball fault.
NORMALIZATION = CHECKPOINTS / "cnn_2d_normalization.json"
MODEL_RATE = 12000  # Hz, the sampling rate the model was trained on

st.set_page_config(page_title="Bearing Fault Recognition", page_icon="⚙️", layout="wide")

@st.cache_resource(show_spinner="Loading trained model…")
def load_model(name):
    path = MODEL_FILES.get(name)
    if path is None or not path.exists():
        raise FileNotFoundError(f"No verified checkpoint is bundled for {name}.")
    model = SpectrogramCNN()
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

@st.cache_data
def load_stats():
    return json.loads(NORMALIZATION.read_text(encoding="utf-8"))

def mat_signal(content, variable=None):
    raw = loadmat(io.BytesIO(content))
    candidates = []
    for key, value in raw.items():
        array = np.asarray(value).squeeze()
        if not key.startswith("_") and array.ndim == 1 and np.issubdtype(array.dtype, np.number):
            candidates.append(key)
    if not candidates:
        raise ValueError("No one-dimensional numeric signal channel was found in the MAT file.")
    key = variable if variable in candidates else next((k for k in candidates if "DE_time" in k), candidates[0])
    return key, np.asarray(raw[key]).squeeze().astype(np.float32), candidates

def prepare(signal, sample_rate):
    if sample_rate not in (12000, 48000):
        raise ValueError("Sampling rate must be 12,000 or 48,000 Hz.")
    if sample_rate == 48000:
        signal = resample_poly(signal, 1, 4).astype(np.float32)
    if len(signal) < WINDOW:
        raise ValueError(f"Signal must contain at least {WINDOW:,} samples.")
    windows = np.lib.stride_tricks.sliding_window_view(signal, WINDOW)[::1024].copy()
    specs = log_stft(windows)
    stats = load_stats()
    waves = (windows - stats["waveform"]["mean"]) / stats["waveform"]["std"]
    specs = (specs - stats["spectrogram"]["mean"]) / stats["spectrogram"]["std"]
    return signal, waves.astype(np.float32), specs.astype(np.float32)

def figure_signal(signal, sample_rate):
    fig, ax = plt.subplots(figsize=(10, 2.8)); ax.plot(np.arange(len(signal)) / sample_rate, signal, lw=.6)
    ax.set(xlabel="Time (s)", ylabel="Amplitude", title="Raw vibration signal"); fig.tight_layout(); return fig

def figure_fft(signal, sample_rate):
    count = min(len(signal), 65536); values = signal[:count] - signal[:count].mean()
    frequency = np.fft.rfftfreq(count, 1 / sample_rate); amplitude = 2 * np.abs(np.fft.rfft(values)) / count
    fig, ax = plt.subplots(figsize=(10, 2.8)); ax.plot(frequency, amplitude, lw=.7)
    ax.set(xlabel="Frequency (Hz)", ylabel="Amplitude", title="FFT magnitude"); fig.tight_layout(); return fig

def figure_spec(spec):
    fig, ax = plt.subplots(figsize=(10, 3)); image = ax.imshow(spec, origin="lower", aspect="auto", cmap="magma")
    ax.set(xlabel="Time frame", ylabel="Frequency bin", title="Normalized log-magnitude spectrogram of the first window"); fig.colorbar(image, ax=ax); fig.tight_layout(); return fig

def image_if_exists(path, caption):
    if path.exists(): st.image(str(path), caption=caption, use_container_width=True)
    else: st.info(f"Not available in this checkout: `{path.relative_to(ROOT)}`")

def prediction_tab():
    st.subheader("Fault prediction")
    left, right = st.columns([1, 2])
    with left:
        model_name = st.selectbox("Verified model", list(MODEL_FILES), help="Only bundled verified checkpoints are shown.")
        sample_paths = sorted(SAMPLES.glob("*.mat"))
        source = st.radio("Input source", ["Built-in CWRU sample", "Upload custom .mat file"])
        if source == "Built-in CWRU sample" and sample_paths:
            chosen = st.selectbox("CWRU sample", sample_paths, format_func=lambda p: p.name)
            content = chosen.read_bytes(); sample_label = chosen.name
        elif source == "Built-in CWRU sample":
            st.error("No built-in sample is available."); return
        else:
            uploaded = st.file_uploader("Upload a CWRU MAT file", type=["mat"])
            if uploaded is None:
                st.info("Upload a .mat file to continue."); return
            content = uploaded.getvalue(); sample_label = uploaded.name
        rate = st.selectbox("Original sampling rate", [12000, 48000], format_func=lambda x: f"{x:,} Hz")
        try:
            key, _, candidates = mat_signal(content)
            key = st.selectbox("Signal channel", candidates, index=candidates.index(key))
            if st.button("Run prediction", type="primary", use_container_width=True):
                signal, _, specs = prepare(mat_signal(content, key)[1], rate)
                model = load_model(model_name)
                with torch.no_grad():
                    probabilities = torch.softmax(model(torch.from_numpy(specs[:, None, :, :])), dim=1).mean(0).numpy()
                # prepare() returns the signal at 12 kHz, so the plots must use that rate.
                st.session_state["prediction"] = (sample_label, key, MODEL_RATE, signal, specs, probabilities, int(probabilities.argmax()))
        except Exception as error:
            st.error(str(error)); return
    result = st.session_state.get("prediction")
    if result:
        sample_label, key, rate, signal, specs, probabilities, predicted = result
        with right:
            st.success(f"Prediction: **{CLASSES[predicted]}**")
            st.metric("Confidence", f"{probabilities[predicted] * 100:.1f}%")
            st.bar_chart(pd.DataFrame({"Probability": probabilities}, index=CLASSES))
        st.caption(f"Input: `{sample_label}` · Channel: `{key}` · Windows: {len(specs):,}")
        st.pyplot(figure_signal(signal, rate), clear_figure=True)
        st.pyplot(figure_fft(signal, rate), clear_figure=True)
        st.pyplot(figure_spec(specs[0]), clear_figure=True)

def performance_tab():
    st.subheader("Model performance")
    st.caption("Committed evaluation artifacts are shown here; the dashboard does not fabricate metrics.")
    c1, c2 = st.columns(2)
    with c1: image_if_exists(ROOT / "results/figures/confusion_matrices.png", "Confusion matrices")
    with c2: image_if_exists(ROOT / "results/figures/learning_curves.png", "Learning curves")
    table = ROOT / "results/tables/classification_report.md"
    if table.exists(): st.markdown(table.read_text(encoding="utf-8"))
    comparison = ROOT / "results/tables/model_comparison.csv"
    if comparison.exists():
        st.markdown("#### Evaluation across unseen motor loads")
        st.dataframe(pd.read_csv(comparison), use_container_width=True)
    st.info("Fault-only Macro-F1 is documented in `results/phase05_status.md`; it is a separate three-class sensitivity experiment.")

def comparison_tab():
    st.subheader("Model comparison")
    image_if_exists(ROOT / "results/figures/model_comparison.png", "Recording-level comparison")
    image_if_exists(ROOT / "results/figures/roc_curves.png", "ROC curves")
    table = ROOT / "results/tables/model_comparison.md"
    if table.exists(): st.markdown(table.read_text(encoding="utf-8"))
    st.markdown("The table shows the three models trained with data augmentation. The prediction tab uses a different model: a 2D CNN trained without augmentation on the recordings at 1, 2 and 3 hp.")

def about_tab():
    st.subheader("About and methodology")
    st.markdown("""**Background.** Bearing faults create characteristic vibration patterns. This project evaluates CNN-based recognition on Case Western Reserve University (CWRU) drive-end recordings.\n\n**Method.** Signals are resampled to 12 kHz when needed, segmented into 2,048-sample windows, converted to Hann log-magnitude STFTs, and normalized using training-only statistics. The primary evaluation uses leave-one-motor-load-out folds at 0, 1, 2 and 3 HP, keeping complete recordings in one partition.\n\n**Research question.** Can waveform and spectrogram CNNs recognize bearing faults at an unseen motor load, and how do augmentation and transfer learning affect generalization?\n\n**Limitations.** The CWRU setup is a single test rig; acquisition rate, fault configuration and fault size remain possible confounds. Results do not establish transfer to new machines or bearings. This is a research prototype, not a safety-certified diagnostic system.""")
    st.markdown("**Dataset source:** [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/)  \n**Repository:** [bearing-fault-recognition](https://github.com/mghanatabady/bearing-fault-recognition)  \n**Zenodo DOI:** [10.5281/zenodo.25534972](https://doi.org/10.5281/zenodo.25534972)")

st.title("Bearing Fault Recognition")
st.caption("CNN-based research dashboard for CWRU vibration signals")
st.info("Research prototype: predictions are experimental and not a certified diagnostic result.")
tabs = st.tabs(["Fault prediction", "Model performance", "Model comparison", "About and methodology"])
with tabs[0]: prediction_tab()
with tabs[1]: performance_tab()
with tabs[2]: comparison_tab()
with tabs[3]: about_tab()
