"""Independently audit completed CUDA artifacts and repeat inference timing."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from cwru import CLASSES, LOADS, ROOT, require
from evaluation import collect, read_json
from experiment import inner_tasks, write_json
from preprocess import OUTPUT, load_partition
from training import MODELS, build_model, configure_seed, to_device

LABELS = list(CLASSES.values())
PROBS = [f"prob_{label}" for label in LABELS]
CUDA_RUN = ROOT / "results/runs/nested-cuda"
EXPECTED_PARAMETERS = {"1d": 36068, "2d": 93412}


def independent_metrics(truth, predicted):
    """Derive metrics directly from a fixed-label confusion matrix."""
    count = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    require(np.isin(truth, LABELS).all() and np.isin(predicted, LABELS).all(), "Invalid class label")
    np.add.at(count, (np.asarray(truth, dtype=int), np.asarray(predicted, dtype=int)), 1)
    support, predicted_count = count.sum(axis=1), count.sum(axis=0)
    require((support > 0).all(), "Missing true class")
    correct = count.diagonal()
    precision = np.divide(correct, predicted_count, out=np.zeros(len(LABELS)), where=predicted_count > 0)
    recall = correct / support
    f1 = 2 * correct / (support + predicted_count)
    return {
        "accuracy": float(correct.sum() / count.sum()), "balanced_accuracy": float(recall.mean()),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                             "f1": float(f1[i]), "support": int(support[i])} for name, i in CLASSES.items()},
        "confusion_matrix": count.tolist(),
    }


def compare_metrics(actual, saved):
    require(actual.keys() == saved.keys(), "Unexpected evaluation metric fields")
    for key, value in actual.items():
        if isinstance(value, dict):
            compare_metrics(value, saved[key])
        else:
            np.testing.assert_allclose(value, saved[key], atol=1e-12, rtol=0, err_msg=key)


def check_checkpoint(path, run):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = MODELS[run["modality"]](run["config"]["dropout"])
    model.load_state_dict(checkpoint["model"], strict=True)
    parameters = list(model.parameters())
    require(sum(p.numel() for p in parameters) == EXPECTED_PARAMETERS[run["modality"]], "Parameter count mismatch")
    require(all(torch.isfinite(t).all() for t in checkpoint["model"].values()), "Non-finite checkpoint")
    optimizer = checkpoint["optimizer"]
    require(len(optimizer["state"]) == len(parameters), "Incomplete optimizer checkpoint")
    require(all(torch.isfinite(t).all() for state in optimizer["state"].values()
                for t in state.values() if torch.is_tensor(t)), "Non-finite optimizer state")
    require(all(group["lr"] == run["config"]["learning_rate"] and
                group["weight_decay"] == run["config"]["weight_decay"] for group in optimizer["param_groups"]),
            "Saved optimizer settings mismatch")
    return checkpoint


def check_history(run):
    history = run["history"]
    require([row["epoch"] for row in history] == list(range(1, len(history) + 1)), "Invalid history epochs")
    require(all(np.isfinite(float(value)) for row in history for value in row.values()), "Non-finite history")
    require(run["device"].startswith("cuda") and run["torch_threads"] == 2, "Unexpected execution environment")


def independently_select(inner, seeds):
    proposals = {}
    for index in sorted({run["task"]["candidate"] for run in inner}):
        fits = [run for run in inner if run["task"]["candidate"] == index]
        require(Counter(run["config"]["seed"] for run in fits) == dict.fromkeys(seeds, 3),
                "Invalid candidate coverage")
        fits.sort(key=lambda run: (seeds.index(run["config"]["seed"]), run["fit_id"]))
        config = fits[0]["config"]
        proposals[index] = {
            "candidate": index, "learning_rate": config["learning_rate"], "dropout": config["dropout"],
            "fits": len(fits), "mean_inner_recording_macro_f1": float(np.mean([
                run["best_validation_recording_macro_f1"] for run in fits
            ])),
        }
    selected = sorted(proposals.values(), key=lambda row: (
        -row["mean_inner_recording_macro_f1"], row["learning_rate"], row["dropout"],
    ))[0]
    durations = {str(seed): int(median(
        run["best_epoch"] for run in inner
        if run["config"]["seed"] == seed and run["task"]["candidate"] == selected["candidate"]
    )) for seed in seeds}
    return {"candidates": list(proposals.values()), "selected": selected, "refit_epochs": durations}


def audit(root):
    torch.set_num_threads(2)
    experiment, inner, outer = collect(root)
    seeds = experiment["settings"]["seeds"]
    expected_inner = {task["path"]: task for load in LOADS for task in inner_tasks(experiment["settings"], load)}
    expected_outer = {(load, model, seed) for load in LOADS for model in MODELS for seed in seeds}
    require(len(inner) == len(expected_inner) == 288 and len(outer) == len(expected_outer) == 24,
            f"Incomplete experiment: {len(inner)} inner, {len(outer)} outer")
    require({run["task"]["path"]: run["task"] for run in inner} == expected_inner, "Unexpected inner grid")
    require({(run["task"]["load"], run["modality"], run["config"]["seed"]) for run in outer} == expected_outer,
            "Unexpected outer grid")

    for run in inner:
        check_history(run)
        folder = root / run["task"]["path"]
        checkpoint = check_checkpoint(folder / "best.pt", run)
        history = run["history"]
        best = max(history, key=lambda row: row["validation_recording_macro_f1"])
        require(checkpoint["epoch"] == run["best_epoch"] == best["epoch"]
                and checkpoint["config"] == run["config"] and checkpoint["fit_id"] == run["fit_id"]
                and checkpoint["modality"] == run["modality"]
                and checkpoint["validation_recording_macro_f1"] == run["best_validation_recording_macro_f1"]
                == best["validation_recording_macro_f1"], "Inner checkpoint provenance mismatch")
        require(len(history) == min(run["config"]["max_epochs"], best["epoch"] + run["config"]["patience"]),
                "Unexpected early stopping epoch")
        standalone = read_json(folder / "history.json")
        require(all(run[key] == value for key, value in standalone.items()), "Mismatched standalone history")

    selections = {}
    for load in LOADS:
        saved = read_json(root / f"selection_load{load}.json")
        for model in MODELS:
            group = [run for run in inner if run["modality"] == model and run["task"]["load"] == load]
            selection = independently_select(group, seeds)
            require(selection == saved[model], f"Selection mismatch: {load} hp {model}")
            selections[load, model] = selection

    assignments = pd.read_csv(OUTPUT / "window_assignments.csv")
    stats = read_json(OUTPUT / "normalization.json")
    rows = []
    probability_checks = 0
    for run in outer:
        check_history(run)
        task = run["task"]
        load, model, seed = task["load"], run["modality"], run["config"]["seed"]
        selection = selections[load, model]
        require(selection["selected"]["candidate"] == task["candidate"]
                and selection["refit_epochs"][str(seed)] == task["epochs"] == len(run["history"]),
                "Outer duration or candidate mismatch")
        config = next(fit["config"] for fit in inner if fit["modality"] == model and fit["task"]["load"] == load
                      and fit["task"]["candidate"] == task["candidate"] and fit["config"]["seed"] == seed)
        require(config == run["config"] == task["config"], "Outer configuration mismatch")
        folder = root / task["path"]
        checkpoint = check_checkpoint(folder / "final.pt", run)
        require(checkpoint["task"] == task, "Outer checkpoint provenance mismatch")
        window = pd.read_csv(folder / "window_predictions.csv")
        recorded = pd.read_csv(folder / "recording_predictions.csv")
        split = assignments.loc[assignments["fit_id"].eq(run["fit_id"])]
        expected = split.loc[split["partition"].eq("test")].reset_index(drop=True)
        train = split.loc[split["partition"].eq("train")]
        pd.testing.assert_frame_equal(window[expected.columns], expected)
        train_stats = stats[run["fit_id"]]
        require(set(train_stats["training_recording_ids"]) == set(train["recording_id"])
                and train_stats["training_windows"] == len(train)
                and not set(train["recording_id"]) & set(expected["recording_id"])
                and set(expected["motor_load_hp"]) == {load}
                and set(train["motor_load_hp"]) == set(LOADS) - {load}, "Outer isolation or normalization mismatch")
        probability = window[PROBS].to_numpy()
        require(window["window_id"].is_unique and recorded["recording_id"].is_unique
                and np.isfinite(probability).all() and (probability >= 0).all(), "Invalid predictions")
        np.testing.assert_allclose(probability.sum(axis=1), 1.0, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(window["prediction"], np.asarray(LABELS)[probability.argmax(axis=1)])

        groups = window.astype(dict.fromkeys(PROBS, np.float32)).groupby("recording_id", sort=True)
        rebuilt = groups[PROBS].mean()
        require(groups["class_label"].nunique().eq(1).all(), "Inconsistent recording labels")
        rebuilt["class_label"] = groups["class_label"].first()
        rebuilt["prediction"] = np.asarray(LABELS)[rebuilt[PROBS].to_numpy().argmax(axis=1)]
        rebuilt["window_count"] = groups.size()
        pd.testing.assert_frame_equal(recorded, rebuilt.reset_index(), atol=1e-7, rtol=0, check_exact=False, check_dtype=False)
        require(len(recorded) == 10, "Expected 10 held-out recordings")
        for name, frame in [("recording", rebuilt), ("window", window)]:
            value = independent_metrics(frame["class_label"], frame["prediction"])
            compare_metrics(value, run[name])
            rows.append({"model": model, "load_hp": load, "seed": seed, "level": name, **value})
        probability_checks += len(window)

    report = root / "report"
    report.mkdir(exist_ok=True)
    write_json(report / "independent_metrics.json", rows)
    receipt = {
        "inner_checkpoints": len(inner), "outer_checkpoints": len(outer), "prediction_file_pairs": len(outer),
        "window_predictions_checked": probability_checks, "recording_predictions_checked": len(outer)*10,
        "training_seconds": sum(row["train_seconds"] for run in inner+outer for row in run["history"]),
        "fit_wall_seconds": sum(run["profile"]["wall_seconds"] for run in inner+outer),
    }
    write_json(report / "audit.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


@torch.inference_mode()
def benchmark(root, warmups=10, repetitions=30):
    experiment, _, outer = collect(root)
    require(len(outer) == 24 and torch.cuda.is_available() and warmups >= 1 and repetitions >= 2,
            "Latency benchmarking requires the complete CUDA experiment and multiple repetitions")
    torch.set_num_threads(experiment["torch_threads"])
    configure_seed(42)
    device = torch.device("cuda")
    require(torch.cuda.get_device_name(device) == experiment["environment"]["gpu"], "Benchmark GPU mismatch")
    batch_size = experiment["settings"]["batch_size"]
    rows = []
    for load in LOADS:
        fit_id = f"test_{load}hp/refit"
        _, waveform, spectrogram = load_partition(fit_id, "test")
        blocks = len(waveform) // batch_size
        inputs = {}
        for key, features in [("1d", waveform), ("2d", spectrogram)]:
            tensor = torch.from_numpy(features[:blocks*batch_size]).unsqueeze(1)
            inputs[key] = [to_device(chunk, device) for chunk in tensor.split(batch_size)]
        for seed in experiment["settings"]["seeds"]:
            models = {}
            for run in outer:
                if run["task"]["load"] == load and run["config"]["seed"] == seed:
                    key = run["modality"]
                    model = build_model(key, run["config"]["dropout"], device).eval()
                    state = torch.load(root / run["task"]["path"] / "final.pt", map_location="cpu", weights_only=True)
                    model.load_state_dict(state["model"])
                    models[key] = model
            for i in range(warmups):
                for key in MODELS:
                    models[key](inputs[key][i % blocks])
            torch.cuda.synchronize(device)
            for i in range(repetitions):
                for key in (("1d", "2d") if i % 2 == 0 else ("2d", "1d")):
                    features = inputs[key][i % blocks]
                    torch.cuda.synchronize(device)
                    start = perf_counter()
                    models[key](features)
                    torch.cuda.synchronize(device)
                    milliseconds = (perf_counter() - start) * 1000
                    rows.append({"model": key, "load_hp": load, "seed": seed, "repetition": i+1,
                                 "batch_size": batch_size, "batch_index": i % blocks,
                                 "milliseconds_per_batch": milliseconds,
                                 "milliseconds_per_window": milliseconds / batch_size})
    report = root / "report"
    report.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(report / "latency_repetitions.csv", index=False)
    write_json(report / "latency_protocol.json", {
        "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__), "batch_size": batch_size,
        "warmups_per_checkpoint": warmups, "repetitions_per_checkpoint": repetitions,
        "scope": "Synchronized host stopwatch for forward only. Full paired batches already on GPU, cyclic order, alternating architecture order.",
    })
    print(f"Saved {len(rows)} synchronized latency measurements.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "latency"])
    parser.add_argument("--output", type=Path, default=CUDA_RUN)
    args = parser.parse_args()
    (audit if args.action == "audit" else benchmark)(args.output)
