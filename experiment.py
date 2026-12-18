"""Pilot and resumable nested CWRU experiment. Each completed fit is published atomically."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import file_digest
from itertools import product
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from threading import Event, Thread
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch.utils.data import DataLoader

from cwru import CLASSES, LOADS, ROOT, require
from preprocess import OUTPUT, load_partition
from training import (
    LABELS, MODELS, BearingWindows, TrainingConfig, aggregate_recordings, build_model,
    configure_seed, fit_inner, outer_refit_epochs, to_device, train_epoch, training_loader,
)


# Write to a temporary file first, so a crash cannot leave a half-written result.
def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")
    os.replace(file.name, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


# Run one fit and record its time and its highest memory use.
def process_profile(function, device):
    process = psutil.Process()
    stop = Event()
    baseline = process.memory_info().rss
    peak = [baseline]

    def sample():
        while not stop.wait(0.05):
            peak[0] = max(peak[0], process.memory_info().rss)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    thread = Thread(target=sample, daemon=True)
    thread.start()
    start = perf_counter()
    try:
        result = function()
    finally:
        peak[0] = max(peak[0], process.memory_info().rss)
        stop.set()
        thread.join()
    scale = 1024**2
    result["profile"] = {
        "wall_seconds": perf_counter() - start,
        "rss_start_mib": baseline / scale,
        "rss_peak_sampled_mib": peak[0] / scale,
        "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / scale if device.type == "cuda" else None,
    }
    return result


# Calculate accuracy, macro scores, per-class scores and the confusion matrix from saved predictions.
def classification_metrics(frame):
    truth, prediction = frame["class_label"], frame["prediction"]
    p, r, f, support = precision_recall_fscore_support(
        truth, prediction, labels=LABELS, zero_division=0,
    )
    require((support > 0).all(), "Expected all four classes in the test set")
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean()),
        "per_class": {name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                             "support": int(support[i])} for name, i in CLASSES.items()},
        "confusion_matrix": confusion_matrix(truth, prediction, labels=LABELS).tolist(),
    }


# Load the data for the final training on three loads, or for the test on the held-out load.
def refit_dataset(fit_id, partition, modality, test_load):
    meta, waveform, spectrogram = load_partition(fit_id, partition)
    expected = {test_load} if partition == "test" else set(LOADS) - {test_load}
    require(set(meta["motor_load_hp"]) == expected and meta["window_id"].is_unique,
            f"{fit_id}: invalid {partition} load or window assignments")
    require(set(meta["class_label"]) == set(LABELS), f"{fit_id}: missing class in {partition}")
    return BearingWindows(meta, waveform if modality == "1d" else spectrogram)


@torch.inference_mode()
def predict_outer(model, dataset, batch_size, device):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size)
    first = next(iter(loader))[0]
    model(to_device(first, device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    probabilities, window_ids, seconds = [], [], []
    # Measure the forward pass only. A GPU works asynchronously, so wait for it before reading the clock.
    for features, _, _, windows in loader:
        features = to_device(features, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        logits = model(features)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds.append(perf_counter() - start)
        probabilities.append(logits.softmax(dim=1).cpu().numpy())
        window_ids.extend(windows)
    probability = np.concatenate(probabilities)
    require(window_ids == dataset.window_ids and np.isfinite(probability).all(), "Invalid outer predictions")
    window = dataset.metadata.copy()
    window[[f"prob_{label}" for label in LABELS]] = probability
    window["prediction"] = np.asarray(LABELS)[probability.argmax(axis=1)]
    recordings = aggregate_recordings(probability, dataset.labels.tolist(), dataset.recording_ids, window_ids)
    return window, recordings, {
        "forward_seconds": sum(seconds), "batches": len(seconds), "windows": len(window),
        "milliseconds_per_batch": 1000 * np.mean(seconds), "milliseconds_per_window": 1000 * sum(seconds) / len(window),
    }


# Train a new network on all three source loads, then test it once on the unseen load.
def fit_outer(task, folder, device):
    modality, load, duration = task["modality"], task["load"], task["epochs"]
    config = TrainingConfig(**task["config"])
    fit_id = f"test_{load}hp/refit"
    configure_seed(config.seed)
    train = refit_dataset(fit_id, "train", modality, load)
    stats = read_json(OUTPUT / "normalization.json")[fit_id]
    require(set(stats["training_recording_ids"]) == set(train.recording_ids)
            and stats["training_windows"] == len(train), "Outer normalization provenance mismatch")
    loader, weights = training_loader(train, config, device)
    model = build_model(modality, config.dropout, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    history = []
    for epoch in range(1, duration + 1):
        start = perf_counter()
        loss = train_epoch(model, loader, optimizer, device, weights)
        history.append({"epoch": epoch, "train_loss": loss, "train_seconds": perf_counter() - start})
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "task": task}, folder / "final.pt")
    # The test data is opened only after training has finished.
    test = refit_dataset(fit_id, "test", modality, load)
    require(not set(train.recording_ids) & set(test.recording_ids), "Outer test recording overlap")
    window, recordings, latency = predict_outer(model, test, config.batch_size, device)
    window.to_csv(folder / "window_predictions.csv", index=False)
    recordings.to_csv(folder / "recording_predictions.csv", index=False)
    return {
        "fit_id": fit_id, "modality": modality, "config": task["config"], "history": history,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "window": classification_metrics(window), "recording": classification_metrics(recordings),
        "latency": latency, "training_seconds": sum(epoch["train_seconds"] for epoch in history),
    }


# Run one fit in a temporary folder and publish the folder only when the fit is complete.
def run_task(root, task, device_name, threads, work_commit):
    torch.set_num_threads(threads)
    device = torch.device(device_name)
    target = root / task["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".partial-", dir=target.parent))
    try:
        if task["kind"] == "inner":
            training = stage / "fit"
            result = process_profile(
                lambda: fit_inner(task["fit_id"], task["modality"], training,
                                  TrainingConfig(**task["config"]), device, timing=True), device,
            )
            for path in training.iterdir():
                path.replace(stage / path.name)
            training.rmdir()
        else:
            result = process_profile(lambda: fit_outer(task, stage, device), device)
        result.update(task=task, git_commit=work_commit, device=str(device), torch_threads=threads)
        write_json(stage / "result.json", result)
        stage.rename(target)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)


# Return a saved result, or None if this fit still has to run. This makes the experiment resumable.
def completed(root, task):
    folder = root / task["path"]
    if not folder.exists():
        return None
    result = read_json(folder / "result.json")
    files = ("best.pt", "history.json") if task["kind"] == "inner" else (
        "final.pt", "window_predictions.csv", "recording_predictions.csv",
    )
    require(result["task"] == task and all((folder / name).stat().st_size > 0 for name in files),
            f"Incomplete or incompatible saved run: {folder}")
    return result


# All combinations of learning rate and dropout.
def configuration_grid(settings):
    common = {key: settings[key] for key in ("batch_size", "max_epochs", "patience", "weight_decay", "balance")}
    return [dict(common, learning_rate=lr, dropout=dropout)
            for lr, dropout in product(settings["learning_rates"], settings["dropouts"])]


# List the inner fits for one test load: 4 settings x 3 seeds x 3 validation loads x 2 networks.
def inner_tasks(settings, load):
    for index, base in enumerate(configuration_grid(settings)):
        for seed in settings["seeds"]:
            for val_load in LOADS:
                if load == val_load:
                    continue
                fit_id = f"test_{load}hp/val_{val_load}hp"
                for modality in MODELS:
                    config = asdict(TrainingConfig(**base, seed=seed))
                    yield {"kind": "inner", "fit_id": fit_id, "modality": modality, "load": load,
                           "candidate": index, "config": config,
                           "path": f"inner/load{load}/{modality}/c{index}/s{seed}/val{val_load}"}


# Choose the setting with the best mean validation score. Ties go to the lower learning rate, then lower dropout.
def select_configuration(results):
    by_candidate = {}
    for row in results:
        by_candidate.setdefault(row["task"]["candidate"], []).append(row)
    candidates = [
        {"candidate": index, "learning_rate": rows[0]["config"]["learning_rate"],
         "dropout": rows[0]["config"]["dropout"], "fits": len(rows),
         "mean_inner_recording_macro_f1": float(np.mean([row["best_validation_recording_macro_f1"] for row in rows]))}
        for index, rows in sorted(by_candidate.items())
    ]
    require(len({row["fits"] for row in candidates}) == 1, "Unequal candidate search budgets")
    selected = min(candidates, key=lambda row: (-row["mean_inner_recording_macro_f1"],
                                                row["learning_rate"], row["dropout"]))
    return candidates, selected, by_candidate[selected["candidate"]]


# Plan the final fits: the chosen setting, trained for the median of the three best inner epochs.
def refit_tasks(root, settings, load, inner):
    selections = {}
    tasks = []
    for modality in MODELS:
        candidates, selected, winning = select_configuration([row for row in inner if row["modality"] == modality])
        epochs = {}
        for seed in settings["seeds"]:
            rows = [row for row in winning if row["config"]["seed"] == seed]
            epochs[str(seed)] = outer_refit_epochs(load, rows)
            tasks.append({"kind": "outer", "load": load, "modality": modality, "config": rows[0]["config"],
                          "epochs": epochs[str(seed)], "candidate": selected["candidate"],
                          "path": f"outer/load{load}/{modality}/s{seed}"})
        selections[modality] = {"candidates": candidates, "selected": selected, "refit_epochs": epochs}
    write_json(root / f"selection_load{load}.json", selections)
    return tasks


def device_report(device):
    return {
        "device": str(device), "torch": str(torch.__version__), "platform": platform.platform(),
        "processor": platform.processor(), "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(), "physical_memory_mib": psutil.virtual_memory().total / 1024**2,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


# Record settings, machine and file hashes. A run can only be resumed if all of them are unchanged.
def prepare_root(root, settings, device, threads):
    root.mkdir(parents=True, exist_ok=True)
    sources = ["experiment.py", "training.py", "models/cnn.py", "cwru.py", "preprocess.py", "data/recording_manifest.csv"]
    inputs = ["waveforms.npy", "spectrograms.npy", "window_assignments.csv", "normalization.json"]
    manifest = {
        "settings": settings, "environment": device_report(device), "git_commit": git_head(),
        "torch_threads": threads,
        "source_sha256": {name: digest(ROOT / name) for name in sources},
        "input_sha256": {name: digest(OUTPUT / name) for name in inputs},
        "tie_break": "Highest mean recording macro-F1, then lower learning rate, then lower dropout.",
        "labels": CLASSES,
    }
    path = root / "experiment.json"
    if path.exists():
        previous = read_json(path)
        for key in ("settings", "environment", "source_sha256", "input_sha256", "labels", "torch_threads"):
            require(previous[key] == manifest[key], f"Cannot resume with different {key}. Use a new output directory.")
    else:
        write_json(path, manifest)
    return manifest["git_commit"]


# Run one fit per network to check the setup and estimate the total time.
def run_pilot(root, settings, device, threads, commit):
    tasks = list(inner_tasks(settings, 0))[:len(MODELS)]
    rows = []
    for task in tasks:
        result = completed(root, task) or run_task(root, task, str(device), threads, commit)
        history = result["history"]
        rows.append({"task": task, "epochs": len(history), "best_epoch": result["best_epoch"],
                     "mean_train_seconds": float(np.mean([row["train_seconds"] for row in history])),
                     "mean_validation_seconds": float(np.mean([row["validation_seconds"] for row in history])),
                     "profile": result["profile"], "device": result["device"], "torch_threads": result["torch_threads"]})
        print(f"Pilot {task['modality']}: {rows[-1]}", flush=True)
    write_json(root / "pilot.json", {"environment": device_report(device), "results": rows})


# Run the nested experiment: for each unseen load, first all inner fits, then selection, then the final fits.
def run_experiment(root, settings, device, threads, workers, commit, limit):
    budget = limit if limit is not None else float("inf")
    require((root / "pilot.json").exists(), "Run the pilot before starting the full search")

    def execute(tasks, executor):
        nonlocal budget
        pending = [task for task in tasks if completed(root, task) is None]
        chosen = pending if budget == float("inf") else pending[:budget]
        jobs = [executor.submit(run_task, root, task, str(device), threads, commit) for task in chosen]
        for job in as_completed(jobs):
            result = job.result()
            print(f"Completed {result['task']['path']} in {result['profile']['wall_seconds']:.1f} s", flush=True)
        budget -= len(chosen)
        return [completed(root, task) for task in tasks]

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for load in LOADS:
            inner = execute(list(inner_tasks(settings, load)), executor)
            if any(row is None for row in inner):
                return
            outer = execute(refit_tasks(root, settings, load, inner), executor)
            if any(row is None for row in outer):
                return


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["pilot", "run"])
    cli.add_argument("--output", type=Path, default=ROOT / "results/runs/nested")
    cli.add_argument("--learning-rates", type=float, nargs="+", default=[0.001, 0.0003])
    cli.add_argument("--dropouts", type=float, nargs="+", default=[0.3, 0.5])
    cli.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    cli.add_argument("--batch-size", type=int, default=64)
    cli.add_argument("--max-epochs", type=int, default=50)
    cli.add_argument("--patience", type=int, default=10)
    cli.add_argument("--weight-decay", type=float, default=0.0001)
    cli.add_argument("--balance", choices=["none", "recording", "class"], default="none")
    cli.add_argument("--device", default="auto")
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--max-new-runs", type=int, help="Stop once this many new complete runs are saved")
    args = cli.parse_args()
    fields = ("learning_rates", "dropouts", "seeds", "batch_size", "max_epochs", "patience", "weight_decay", "balance")
    settings = {key: getattr(args, key) for key in fields}
    for key in ("learning_rates", "dropouts", "seeds"):
        require(len(set(settings[key])) == len(settings[key]), f"Duplicate {key}")
    require(all(lr > 0 for lr in args.learning_rates) and all(0 <= p < 1 for p in args.dropouts)
            and min(args.batch_size, args.max_epochs, args.patience, args.threads, args.workers) >= 1
            and args.weight_decay >= 0 and (args.max_new_runs is None or args.max_new_runs >= 0),
            "Invalid experiment configuration")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    require(device.type in {"cpu", "cuda"} and (device.type != "cuda" or args.workers == 1),
            "Use CPU or a single CUDA worker")
    root = args.output.resolve()
    commit = prepare_root(root, settings, device, args.threads)
    if args.stage == "pilot":
        run_pilot(root, settings, device, args.threads, commit)
    else:
        run_experiment(root, settings, device, args.threads, args.workers, commit, args.max_new_runs)


if __name__ == "__main__":
    main()
