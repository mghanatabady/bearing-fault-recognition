"""Fault-only CUDA experiment with read-only access to the primary inputs."""

import argparse
from functools import lru_cache
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader

from cwru import LOADS, ROOT, inspect_recordings, require
from experiment import completed, device_report, digest, git_head, inner_tasks, process_profile, read_json, refit_tasks, write_json
from preprocess import OUTPUT, make_features, normalize_rows
from training import MODELS, BearingWindows, TrainingConfig, configure_seed, to_device, train_epoch, training_loader

RUN = ROOT / "results/runs/fault-only-cuda"
PRIMARY = ROOT / "results/runs/nested-cuda"
# This check leaves out the normal class. All 36 fault recordings were measured at 12 kHz,
# so the networks cannot use the original sampling rate as a clue.
CLASSES = {"inner_race": 0, "ball": 1, "outer_race": 2}
LABELS = tuple(CLASSES.values())
PROBS = [f"prob_{label}" for label in LABELS]
ARRAYS = {"1d": "waveforms.npy", "2d": "spectrograms.npy"}
MODALITIES = {"1d": "waveform", "2d": "spectrogram"}
PARAMETERS = {"1d": 35939, "2d": 93283}
THREADS = 2


def primary_inventory():
    return {path.relative_to(PRIMARY).as_posix(): digest(path) for path in sorted(PRIMARY.rglob("*")) if path.is_file()}


@lru_cache(maxsize=1)
def raw_array(modality):
    return np.load(OUTPUT / ARRAYS[modality], mmap_mode="r", allow_pickle=False)


# Select the fault windows of the primary dataset and compute new normalization values for them.
def prepare():
    require(RUN.resolve().parent == PRIMARY.resolve().parent and RUN.resolve() != PRIMARY.resolve(),
            "Unsafe fault-only output location")
    folder = RUN / "data"
    folder.mkdir(parents=True, exist_ok=True)
    manifest, signals = inspect_recordings()
    selected = manifest.loc[manifest["fault_type"].isin(CLASSES)].copy()
    require(len(manifest) == 40 and len(selected) == 36 and selected["sampling_rate_hz"].eq(12000).all(),
            "Expected 36 native 12 kHz fault recordings and four excluded normals")
    require(selected.groupby(["motor_load_hp", "fault_type"]).size().to_dict() ==
            {(load, fault): 3 for load in LOADS for fault in CLASSES}, "Unexpected load/class counts")
    selected["primary_class_label"] = selected["class_label"]
    selected["class_label"] = selected["fault_type"].map(CLASSES)
    originals = pd.read_csv(OUTPUT / "windows.csv")
    windows = originals.loc[originals["recording_id"].isin(selected["recording_id"])].copy()
    mapping = selected.set_index("recording_id")["class_label"]
    windows["class_label"] = windows["recording_id"].map(mapping)
    rebuilt, wave, spec = make_features(selected, signals)
    pd.testing.assert_frame_equal(windows.drop(columns="array_row").reset_index(drop=True),
                                  rebuilt.drop(columns="array_row"))
    for features, name in [(wave, "1d"), (spec, "2d")]:
        np.testing.assert_array_equal(features, raw_array(name)[windows["array_row"].to_numpy()])
        require(np.isfinite(features).all(), "Invalid fault-only features")
    assignments = pd.read_csv(OUTPUT / "window_assignments.csv")
    assignments = assignments.loc[assignments["recording_id"].isin(mapping.index)].copy()
    assignments["class_label"] = assignments["recording_id"].map(mapping)
    stats = {}
    for fit_id, fit in assignments.groupby("fit_id"):
        test = int(fit["test_load_hp"].iloc[0])
        validation = fit["validation_load_hp"].iloc[0]
        expected = {"test": {test}, "train": set(LOADS) - {test}}
        if pd.notna(validation):
            expected["validation"] = {int(validation)}
            expected["train"].remove(int(validation))
        require(set(fit["partition"]) == set(expected) and fit["window_id"].is_unique and
                set(fit["window_id"]) == set(windows["window_id"]) and
                fit.groupby("recording_id")["partition"].nunique().eq(1).all(), f"{fit_id}: overlap or coverage")
        for part, loads in expected.items():
            data = fit.loc[fit["partition"].eq(part)]
            require(set(data["motor_load_hp"]) == loads and set(data["class_label"]) == set(LABELS),
                    f"{fit_id}: {part} load or label mismatch")
        train = fit.loc[fit["partition"].eq("train")]
        rows = train["array_row"].to_numpy()
        record = {"training_recording_ids": sorted(train["recording_id"].unique()), "training_windows": len(rows)}
        for modality, name in MODALITIES.items():
            array = raw_array(modality)
            values = array[rows]
            scale = {"mean": float(values.mean(dtype=np.float64)), "std": float(values.std(dtype=np.float64))}
            require(scale["std"] > 0, "Degenerate training scale")
            for part in expected:
                ids = fit.loc[fit["partition"].eq(part), "array_row"].to_numpy()
                normalized = normalize_rows(array, ids, scale)
                require(np.isfinite(normalized).all(), f"{fit_id}: {part} normalization")
                if part == "train":
                    np.testing.assert_allclose([normalized.mean(dtype=np.float64), normalized.std(dtype=np.float64)],
                                               [0, 1], atol=1e-5)
            record[name] = scale
        stats[fit_id] = record
    require(len(stats) == 16, "Expected twelve inner fits and four refits")
    artifacts = {"recording_manifest.csv": selected, "windows.csv": windows, "window_assignments.csv": assignments}
    for name, data in artifacts.items():
        destination = folder / name
        if destination.exists():
            pd.testing.assert_frame_equal(pd.read_csv(destination), data.reset_index(drop=True), check_dtype=False)
        else:
            data.to_csv(destination, index=False)
    path = folder / "normalization.json"
    if path.exists():
        require(read_json(path) == stats, "Fault-only training normalization changed")
    else:
        write_json(path, stats)
    inventory_path = RUN / "primary_inventory.json"
    inventory = primary_inventory()
    if inventory_path.exists():
        require(read_json(inventory_path) == inventory, "Primary experiment files changed")
    else:
        write_json(inventory_path, inventory)
    print(f"Verified 36 fault recordings, {len(windows)} aligned pairs and {len(stats)} isolated normalization fits.", flush=True)


@lru_cache(maxsize=1)
def prepared_data():
    return (pd.read_csv(RUN / "data/window_assignments.csv"), read_json(RUN / "data/normalization.json"))


def dataset(fit_id, part, modality, limit=None):
    index, stats = prepared_data()
    meta = index.loc[index["fit_id"].eq(fit_id) & index["partition"].eq(part)].reset_index(drop=True)
    require(not meta.empty and set(meta["class_label"]) == set(LABELS), f"{fit_id}: invalid {part}")
    if part == "train":
        require(sorted(meta["recording_id"].unique()) == stats[fit_id]["training_recording_ids"] and
                len(meta) == stats[fit_id]["training_windows"], "Training normalization provenance mismatch")
    if limit is not None:
        meta = meta.groupby("recording_id", sort=False).head(limit)
    values = normalize_rows(raw_array(modality), meta["array_row"].to_numpy(), stats[fit_id][MODALITIES[modality]])
    return BearingWindows(meta, values)


def build_model(modality, dropout, device):
    model = MODELS[modality](dropout)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(LABELS))
    require(sum(p.numel() for p in model.parameters()) == PARAMETERS[modality], "Parameter count mismatch")
    model = model.to(device)
    return model.to(memory_format=torch.channels_last) if modality == "2d" else model


def aggregate(window):
    require(window["window_id"].is_unique, "Duplicate window")
    groups = window.groupby("recording_id", sort=True)
    require(groups["class_label"].nunique().eq(1).all(), "Inconsistent recording labels")
    recording = groups[PROBS].mean()
    recording["class_label"] = groups["class_label"].first()
    recording["prediction"] = recording[PROBS].to_numpy().argmax(axis=1)
    recording["window_count"] = groups.size()
    return recording.reset_index()


@torch.inference_mode()
def predict(model, data, batch_size, device, validation):
    model.eval()
    blocks, ids, loss = [], [], 0.0
    for values, targets, _, windows in DataLoader(data, batch_size=batch_size):
        logits = model(to_device(values, device))
        if validation:
            loss += nn.functional.cross_entropy(logits, targets.to(device), reduction="sum").item()
        blocks.append(logits.softmax(1).cpu().numpy())
        ids.extend(windows)
    probability = np.concatenate(blocks)
    require(ids == data.window_ids and np.isfinite(probability).all() and np.isfinite(loss), "Invalid predictions")
    frame = data.metadata.copy()
    frame[PROBS] = probability
    frame["prediction"] = probability.argmax(axis=1)
    return frame, aggregate(frame), loss / len(data)


def score(frame):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    truth, pred = frame["class_label"], frame["prediction"]
    p, r, f, support = precision_recall_fscore_support(truth, pred, labels=LABELS, zero_division=0)
    require((support > 0).all(), "Missing evaluation class")
    confusion = confusion_matrix(truth, pred, labels=range(4))[:3, :3 + int(pred.eq(3).any())]
    return {"accuracy": float(truth.eq(pred).mean()), "balanced_accuracy": float(r.mean()),
            "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean()),
            "per_class": {name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                 "support": int(support[i])} for name, i in CLASSES.items()},
            "confusion_matrix": confusion.tolist(), "normal_errors": int(pred.eq(3).sum())}


def fit(task, folder, device):
    inner = task["kind"] == "inner"
    modality, load = task["modality"], task["load"]
    fit_id = task["fit_id"] if inner else f"test_{load}hp/refit"
    config = TrainingConfig(**task["config"])
    require(config.balance == "none", "Primary experiment used unweighted training")
    configure_seed(config.seed)
    train = dataset(fit_id, "train", modality, config.windows_per_recording)
    require(load not in set(train.metadata["motor_load_hp"]), "Training load leakage")
    validation = dataset(fit_id, "validation", modality, config.windows_per_recording) if inner else None
    if inner:
        require(load not in set(validation.metadata["motor_load_hp"]) and
                not set(train.recording_ids) & set(validation.recording_ids), "Validation leakage")
    loader, weights = training_loader(train, config, device)
    model = build_model(modality, config.dropout, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    history = []
    best_score, best_epoch = -1.0, 0
    for epoch in range(1, (config.max_epochs if inner else task["epochs"]) + 1):
        start = perf_counter()
        loss = train_epoch(model, loader, optimizer, device, weights)
        row = {"epoch": epoch, "train_loss": loss, "train_seconds": perf_counter() - start}
        if inner:
            start = perf_counter()
            _, recording, loss = predict(model, validation, config.batch_size, device, validation=True)
            value = float(f1_score(recording["class_label"], recording["prediction"],
                                   labels=LABELS, average="macro", zero_division=0))
            row.update(validation_loss=loss, validation_recording_macro_f1=value,
                       validation_seconds=perf_counter()-start)
            if value > best_score:
                best_score, best_epoch = value, epoch
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "fit_id": fit_id, "modality": modality, "config": task["config"], "epoch": epoch,
                            "validation_recording_macro_f1": value}, folder / "best.pt")
        history.append(row)
        if inner and epoch - best_epoch >= config.patience:
            break
    result = {"fit_id": fit_id, "modality": modality, "config": task["config"], "device": str(device),
              "history": history, "parameters": PARAMETERS[modality],
              "training_seconds": sum(row["train_seconds"] for row in history)}
    if inner:
        result.update(best_epoch=best_epoch, best_validation_recording_macro_f1=best_score)
        write_json(folder / "history.json", result)
    else:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "task": task}, folder / "final.pt")
        test = dataset(fit_id, "test", modality)
        require(set(test.metadata["motor_load_hp"]) == {load} and
                not set(train.recording_ids) & set(test.recording_ids), "Outer recording leakage")
        window, recording, _ = predict(model, test, config.batch_size, device, validation=False)
        window.to_csv(folder / "window_predictions.csv", index=False)
        recording.to_csv(folder / "recording_predictions.csv", index=False)
        result.update(window=score(window), recording=score(recording))
    return result


# Make sure that the code, inputs and machine are the same as in the primary experiment.
def provenance(device):
    primary = read_json(PRIMARY / "experiment.json")
    environment = device_report(device)
    require(environment["gpu"] == primary["environment"]["gpu"] == "NVIDIA GeForce RTX 4060 Laptop GPU" and
            environment["torch"] == primary["environment"]["torch"], "Unexpected CUDA environment")
    sources = primary["source_sha256"] | {"fault_only.py": digest(ROOT / "fault_only.py")}
    require(all(digest(ROOT / name) == value for name, value in sources.items()), "Training source changed")
    inputs = primary["input_sha256"]
    require(all(digest(OUTPUT / name) == value for name, value in inputs.items()), "Primary feature inputs changed")
    inventory = RUN / "primary_inventory.json"
    require(inventory.is_file(), "Run data preparation first")
    expected = {
        "settings": primary["settings"], "environment": environment, "torch_threads": THREADS,
        "source_sha256": sources, "input_sha256": inputs, "labels": CLASSES,
        "fault_data_sha256": {path.name: digest(path) for path in (RUN / "data").iterdir() if path.is_file()},
        "primary_inventory_sha256": digest(inventory), "tie_break": primary["tie_break"],
    }
    path = RUN / "experiment.json"
    if path.exists():
        current = read_json(path)
        require(all(current[key] == value for key, value in expected.items()), "Cannot resume changed experiment")
        return current
    current = expected | {"git_commit": git_head()}
    write_json(path, current)
    return current


# Run one fit in a temporary folder and publish it only when it is complete.
def run_task(task, device, commit):
    target = RUN / task["path"]
    result = completed(RUN, task)
    if result:
        return result
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=".partial-", dir=target.parent)).resolve()
    require(staged.parent == target.parent.resolve() and staged.is_relative_to(RUN.resolve()), "Unsafe staging path")
    try:
        result = process_profile(lambda: fit(task, staged, device), device)
        result.update(task=task, git_commit=commit, torch_threads=THREADS)
        write_json(staged / "result.json", result)
        staged.rename(target)
    finally:
        if staged.exists():
            shutil.rmtree(staged)
    print(f"Completed {task['path']} in {result['profile']['wall_seconds']:.2f} s", flush=True)
    return result


def pilot(settings, device, commit):
    results = []
    for task in list(inner_tasks(settings, 0))[:2]:
        task = task | {"path": f"pilot/{task['modality']}", "config": task["config"] | {
            "max_epochs": 2, "windows_per_recording": 2,
        }}
        result = run_task(task, device, commit)
        # Check three unequal logits, gradients, and the saved state independently of the fit.
        model = build_model(task["modality"], task["config"]["dropout"], device)
        checkpoint = torch.load(RUN / task["path"] / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"], strict=True)
        data = dataset(task["fit_id"], "train", task["modality"], 2)
        y = model(to_device(data.features[:4], device))
        require(y.shape == (4, 3) and torch.isfinite(y).all(), "Unexpected pilot logits")
        y.sum().backward()
        require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()), "Invalid pilot gradients")
        results.append(dict(result, training_windows=len(data), validation_windows=18))
    write_json(RUN / "pilot.json", {"results": results, "environment": device_report(device)})


def run():
    torch.set_num_threads(THREADS)
    require(torch.cuda.is_available(), "CUDA is required")
    device = torch.device("cuda")
    return device, provenance(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "pilot", "run"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
        return
    device, experiment = run()
    settings, commit = experiment["settings"], experiment["git_commit"]
    if args.action == "pilot":
        pilot(settings, device, commit)
        return
    require((RUN / "pilot.json").exists(), "Complete the technical pilot first")
    for load in LOADS:
        inner = [run_task(task, device, commit) for task in inner_tasks(settings, load)]
        for task in refit_tasks(RUN, settings, load, inner):
            run_task(task, device, commit)


if __name__ == "__main__":
    main()
