"""Train and select CWRU models on inner development splits."""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
import re
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from cwru import CLASSES, LOADS, require
from models.cnn import SpectrogramCNN, WaveformCNN
from preprocess import FRAMES, FREQUENCIES, OUTPUT, WINDOW, load_partition

# "1d" is the waveform network and "2d" is the spectrogram network.
MODELS = {"1d": WaveformCNN, "2d": SpectrogramCNN}
LABELS = list(CLASSES.values())
INNER_FIT = re.compile(r"test_([0-3])hp/val_([0-3])hp")


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 64
    max_epochs: int = 50
    patience: int = 10
    dropout: float = 0.3
    seed: int = 42
    balance: str = "none"
    # Set only for a smoke test. The default uses every window.
    windows_per_recording: int | None = None


# Fix all random numbers, so a run can be repeated with the same result.
def configure_seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


# One item is a window, its class, its recording ID and its window ID.
class BearingWindows(Dataset):
    def __init__(self, metadata, features):
        self.metadata = metadata.reset_index(drop=True)
        self.features = torch.from_numpy(features).unsqueeze(1)
        self.labels = torch.as_tensor(metadata["class_label"].to_numpy(copy=True), dtype=torch.long)
        self.recording_ids = metadata["recording_id"].tolist()
        self.window_ids = metadata["window_id"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.features[index], self.labels[index], self.recording_ids[index], self.window_ids[index]


# Load the training and validation windows of one inner fit. The test load is never loaded here.
def development_data(fit_id, modality, windows_per_recording=None):
    match = INNER_FIT.fullmatch(fit_id)
    require(match is not None and match[1] != match[2], f"Expected an inner development fit, got {fit_id}")
    require(modality in MODELS, f"Unknown modality: {modality}")
    require(windows_per_recording is None or windows_per_recording >= 1, "Invalid smoke window cap")
    test_load, val_load = map(int, match.groups())
    datasets = {}
    for partition, expected in [("train", set(LOADS) - {test_load, val_load}), ("validation", {val_load})]:
        meta, waveform, spectrogram = load_partition(fit_id, partition)
        require(set(meta["motor_load_hp"]) == expected, f"{fit_id}: unexpected {partition} loads")
        require(set(meta["class_label"]) == set(LABELS), f"{fit_id}: missing class in {partition}")
        require(meta["window_id"].is_unique, f"{fit_id}: duplicate {partition} window")
        if partition == "train":
            stats = json.loads((OUTPUT / "normalization.json").read_text(encoding="utf-8"))[fit_id]
            require(set(stats["training_recording_ids"]) == set(meta["recording_id"])
                    and stats["training_windows"] == len(meta), "Inner normalization provenance mismatch")
        features = waveform if modality == "1d" else spectrogram
        shape = (WINDOW,) if modality == "1d" else (FREQUENCIES, FRAMES)
        require(features.shape == (len(meta), *shape), f"{fit_id}: invalid {modality} inputs")
        if windows_per_recording is not None:
            meta = meta.groupby("recording_id", sort=False).head(windows_per_recording)
            features = features[meta.index.to_numpy()]
        datasets[partition] = BearingWindows(meta, features)
    require(not set(datasets["train"].recording_ids) & set(datasets["validation"].recording_ids),
            f"{fit_id}: train/validation recording overlap")
    return datasets["train"], datasets["validation"]


# Create shuffled batches. Balancing by class or recording is optional and was not used in the final runs.
def training_loader(dataset, config, device):
    generator = torch.Generator().manual_seed(config.seed)
    sampler, weights = None, None
    if config.balance == "recording":
        counts = dataset.metadata.groupby("recording_id")["window_id"].transform("size")
        sampler = WeightedRandomSampler(1.0 / counts.to_numpy(), len(dataset), generator=generator)
    elif config.balance == "class":
        counts = torch.bincount(dataset.labels, minlength=len(LABELS))
        require(bool(torch.all(counts > 0)), "Missing training class")
        weights = (len(dataset) / (len(LABELS) * counts)).to(device)
    else:
        require(config.balance == "none", "Balance must be none, class or recording")
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=sampler is None,
                        sampler=sampler, generator=generator)
    return loader, weights


def aggregate_recordings(probabilities, labels, recording_ids, window_ids):
    """Average probabilities per recording, then choose its most probable class."""
    require(len(set(window_ids)) == len(window_ids), "Duplicate prediction window")
    columns = [f"prob_{label}" for label in LABELS]
    frame = pd.DataFrame(probabilities, columns=columns)
    frame["recording_id"] = recording_ids
    frame["class_label"] = labels
    groups = frame.groupby("recording_id", sort=True)
    require(groups["class_label"].nunique().eq(1).all(), "Inconsistent labels in a recording")
    result = groups[columns].mean()
    result["class_label"] = groups["class_label"].first()
    result["prediction"] = np.asarray(LABELS)[result[columns].to_numpy().argmax(axis=1)]
    result["window_count"] = groups.size()
    return result.reset_index()


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    probabilities, labels, records, windows = [], [], [], []
    loss = 0.0
    # Collect the class probabilities of every window, then score whole recordings.
    for features, target, recording_ids, window_ids in loader:
        logits = model(to_device(features, device))
        loss += nn.functional.cross_entropy(logits, target.to(device), reduction="sum").item()
        probabilities.append(logits.softmax(dim=1).cpu().numpy())
        labels.extend(target.tolist())
        records.extend(recording_ids)
        windows.extend(window_ids)
    probabilities = np.concatenate(probabilities)
    require(np.isfinite(loss) and np.isfinite(probabilities).all(), "Non-finite validation results")
    predictions = aggregate_recordings(probabilities, labels, records, windows)
    score = f1_score(predictions["class_label"], predictions["prediction"], labels=LABELS,
                     average="macro", zero_division=0)
    return loss / len(loader.dataset), float(score)


def build_model(modality, dropout, device):
    model = MODELS[modality](dropout).to(device)
    return model.to(memory_format=torch.channels_last) if modality == "2d" else model


def to_device(features, device):
    if features.ndim == 4:
        return features.to(device, memory_format=torch.channels_last)
    return features.to(device)


# Train for one pass over the training windows and return the mean loss.
def train_epoch(model, loader, optimizer, device, weights=None):
    model.train()
    criterion = nn.CrossEntropyLoss(weight=weights, reduction="sum")
    total_loss, total_weight = 0.0, 0.0
    for features, target, _, _ in loader:
        features, target = to_device(features, device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = criterion(model(features), target)
        denominator = len(target) if weights is None else weights[target].sum()
        loss = loss_sum / denominator
        require(bool(torch.isfinite(loss)), "Non-finite training loss")
        loss.backward()
        optimizer.step()
        total_loss += loss_sum.item()
        total_weight += float(denominator)
    return total_loss / total_weight


# Train one network with early stopping and save the epoch with the best validation macro-F1.
def fit_inner(fit_id, modality, output_dir, config=TrainingConfig(), device=None, *, timing=False):
    require(config.max_epochs >= 1 and config.patience >= 1 and config.batch_size >= 1
            and config.learning_rate > 0 and config.weight_decay >= 0, "Invalid training configuration")
    configure_seed(config.seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train, validation = development_data(fit_id, modality, config.windows_per_recording)
    loader, weights = training_loader(train, config, device)
    validation_loader = DataLoader(validation, batch_size=config.batch_size)
    model = build_model(modality, config.dropout, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    history = []
    best_score, best_epoch = -1.0, 0
    for epoch in range(1, config.max_epochs + 1):
        start = perf_counter()
        train_loss = train_epoch(model, loader, optimizer, device, weights)
        train_seconds = perf_counter() - start
        val_loss, score = evaluate(model, validation_loader, device)
        row = {"epoch": epoch, "train_loss": train_loss,
               "validation_loss": val_loss, "validation_recording_macro_f1": score}
        if timing:
            row.update(train_seconds=train_seconds, validation_seconds=perf_counter() - start - train_seconds)
        history.append(row)
        # Keep the first epoch that reaches the best score.
        if score > best_score:
            best_epoch, best_score = epoch, score
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "fit_id": fit_id, "modality": modality, "config": asdict(config),
                        "epoch": epoch, "validation_recording_macro_f1": score}, output_dir / "best.pt")
        # Early stopping: no improvement for `patience` epochs.
        if epoch - best_epoch >= config.patience:
            break
    result = {"fit_id": fit_id, "modality": modality, "config": asdict(config), "device": str(device),
              "best_epoch": best_epoch, "best_validation_recording_macro_f1": best_score, "history": history}
    (output_dir / "history.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def outer_refit_epochs(outer_load, inner_results):
    """Select the median best epoch over the three full inner fits for one seed and configuration."""
    expected = {f"test_{outer_load}hp/val_{load}hp" for load in LOADS if load != outer_load}
    require(outer_load in LOADS and len(inner_results) == 3
            and {result["fit_id"] for result in inner_results} == expected, "Expected all three inner validation fits")
    first = inner_results[0]
    require(all(result["modality"] == first["modality"] and result["config"] == first["config"]
                and result["config"]["windows_per_recording"] is None
                and 1 <= result["best_epoch"] <= result["config"]["max_epochs"]
                for result in inner_results), "Refit requires one shared full-run configuration and valid epochs")
    return int(median(result["best_epoch"] for result in inner_results))
