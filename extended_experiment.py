"""Extended study: data augmentation and a pretrained ResNet-18, tested like the two original CNNs.

The folds, seeds, search grid, early stopping and refit rule are the same as in experiment.py, so the scores
can be compared directly. This runner is a separate file because the original runs are tied to the exact
content of experiment.py and training.py. It adds three things: training-only augmentation, transfer
learning, and accuracy for every epoch.

Example:
    python extended_experiment.py pilot
    python extended_experiment.py run --models 1d_aug 2d_aug resnet18_aug
"""

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from augmentation import augment_spectrograms, augment_waveforms
from cwru import CLASSES, LOADS, ROOT, require
from experiment import (
    classification_metrics, configuration_grid, device_report, digest, git_head, read_json, refit_dataset,
    select_configuration, write_json,
)
from models.cnn import SpectrogramCNN, WaveformCNN
from models.transfer import ResNet18Transfer
from preprocess import OUTPUT
from training import (
    LABELS, TrainingConfig, aggregate_recordings, configure_seed, development_data, outer_refit_epochs,
    training_loader,
)


@dataclass(frozen=True)
class ModelSpec:
    build: Callable            # Takes the dropout rate and returns a new network.
    features: str              # "1d" loads waveforms and "2d" loads spectrograms.
    augment: Callable | None   # Applied to training batches only.
    mixed_precision: bool = False


MODELS = {
    "1d": ModelSpec(WaveformCNN, "1d", None),
    "2d": ModelSpec(SpectrogramCNN, "2d", None),
    "resnet18": ModelSpec(ResNet18Transfer, "2d", None, mixed_precision=True),
    "1d_aug": ModelSpec(WaveformCNN, "1d", augment_waveforms),
    "2d_aug": ModelSpec(SpectrogramCNN, "2d", augment_spectrograms),
    "resnet18_aug": ModelSpec(ResNet18Transfer, "2d", augment_spectrograms, mixed_precision=True),
}
# The original run already covers "1d" and "2d". They stay available here as a check on another device.
DEFAULT_MODELS = ["1d_aug", "2d_aug", "resnet18_aug"]
DEFAULT_OUTPUT = ROOT / "results/runs/extended"
# A saved run can only be continued with the same version of these files.
SOURCES = ["extended_experiment.py", "augmentation.py", "models/transfer.py", "models/cnn.py",
           "experiment.py", "training.py", "preprocess.py", "cwru.py"]
INPUTS = ["waveforms.npy", "spectrograms.npy", "window_assignments.csv", "normalization.json"]


def choose_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def forward(model, features, spec, device):
    # ResNet-18 uses 16-bit arithmetic on a GPU to save time. The loss is always computed in 32 bit.
    enabled = spec.mixed_precision and device.type != "cpu"
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled):
        logits = model(features.to(device))
    return logits.float()


def train_epoch(model, loader, optimizer, spec, generator, device):
    """Train for one pass over the data and return the mean loss and the window accuracy.

    Both values are collected while the network learns, with dropout and augmentation switched on.
    Training accuracy can therefore be lower than validation accuracy.
    """
    model.train()
    loss_sum, correct = 0.0, 0
    for features, target, _, _ in loader:
        if spec.augment is not None:
            features = spec.augment(features, generator)
        target = target.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = forward(model, features, spec, device)
        loss = F.cross_entropy(logits, target)
        require(bool(torch.isfinite(loss)), "Non-finite training loss")
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(target)
        correct += (logits.argmax(dim=1) == target).sum().item()
    return loss_sum / len(loader.dataset), correct / len(loader.dataset)


@torch.inference_mode()
def predict(model, dataset, spec, batch_size, device):
    """Return the mean loss, one row per window and one row per recording. Nothing is augmented here."""
    model.eval()
    loss_sum, probabilities = 0.0, []
    for features, target, _, _ in DataLoader(dataset, batch_size=batch_size):
        logits = forward(model, features, spec, device)
        loss_sum += F.cross_entropy(logits, target.to(device), reduction="sum").item()
        probabilities.append(logits.softmax(dim=1).cpu().numpy())
    probability = np.concatenate(probabilities)
    require(np.isfinite(probability).all(), "Non-finite predictions")
    windows = dataset.metadata.copy()
    windows[[f"prob_{label}" for label in LABELS]] = probability
    windows["prediction"] = np.asarray(LABELS)[probability.argmax(axis=1)]
    # A recording gets the class with the highest mean probability over its windows.
    recordings = aggregate_recordings(probability, dataset.labels.tolist(), dataset.recording_ids, dataset.window_ids)
    return loss_sum / len(dataset), windows, recordings


def start_training(spec, config, dataset, device):
    """Create the network, optimizer, shuffled batches and augmentation generator for one seed."""
    model = spec.build(config.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loader, _ = training_loader(dataset, config, device)
    return model, optimizer, loader, torch.Generator().manual_seed(config.seed)


def fit_inner(task, device):
    """Train on two loads and validate on a third one. The held-out test load is never loaded here."""
    spec, config = MODELS[task["modality"]], TrainingConfig(**task["config"])
    configure_seed(config.seed)
    train, validation = development_data(task["fit_id"], spec.features)
    model, optimizer, loader, generator = start_training(spec, config, train, device)
    history, best_score, best_epoch = [], -1.0, 0
    for epoch in range(1, config.max_epochs + 1):
        loss, accuracy = train_epoch(model, loader, optimizer, spec, generator, device)
        validation_loss, windows, recordings = predict(model, validation, spec, config.batch_size, device)
        score = classification_metrics(recordings)["macro_f1"]
        history.append({
            "epoch": epoch, "train_loss": loss, "train_accuracy": accuracy, "validation_loss": validation_loss,
            "validation_accuracy": float((windows["prediction"] == windows["class_label"]).mean()),
            "validation_recording_macro_f1": score,
        })
        if score > best_score:
            best_score, best_epoch = score, epoch
        # Early stopping: the score has not improved for `patience` epochs.
        if epoch - best_epoch >= config.patience:
            break
    # Inner networks only choose the settings and the number of epochs, so their weights are not saved.
    return {"history": history, "best_epoch": best_epoch, "best_validation_recording_macro_f1": best_score}


def fit_outer(task, folder, device):
    """Train again on all three source loads, then test once on the held-out load."""
    spec, config, load = MODELS[task["modality"]], TrainingConfig(**task["config"]), task["load"]
    configure_seed(config.seed)
    train = refit_dataset(task["fit_id"], "train", spec.features, load)
    model, optimizer, loader, generator = start_training(spec, config, train, device)
    history, start = [], perf_counter()
    for epoch in range(1, task["epochs"] + 1):
        loss, accuracy = train_epoch(model, loader, optimizer, spec, generator, device)
        history.append({"epoch": epoch, "train_loss": loss, "train_accuracy": accuracy})
    seconds = perf_counter() - start
    # The test data is opened only after training has finished.
    test = refit_dataset(task["fit_id"], "test", spec.features, load)
    require(not set(train.recording_ids) & set(test.recording_ids), "Outer test recording overlap")
    _, windows, recordings = predict(model, test, spec, config.batch_size, device)
    windows.to_csv(folder / "window_predictions.csv", index=False)
    recordings.to_csv(folder / "recording_predictions.csv", index=False)
    torch.save({"model": model.state_dict(), "task": task}, folder / "final.pt")
    return {"history": history, "training_seconds": seconds,
            "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "window": classification_metrics(windows), "recording": classification_metrics(recordings)}


def run_task(root, task, device):
    """Run one fit, or return its saved result if it is already finished."""
    folder = root / task["path"]
    saved = folder / "result.json"
    if saved.is_file():
        result = read_json(saved)
        require(result["task"] == task, f"Saved run has other settings: {folder}")
        return result
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    result = fit_inner(task, device) if task["kind"] == "inner" else fit_outer(task, folder, device)
    result.update(task=task, modality=task["modality"], fit_id=task["fit_id"], config=task["config"],
                  device=str(device), wall_seconds=perf_counter() - start)
    # result.json is written last, so its presence means that the fit is complete.
    write_json(saved, result)
    print(f"Completed {task['path']} in {result['wall_seconds']:.1f} s", flush=True)
    return result


def inner_tasks(settings, name, load):
    """List every combination of settings, seed and validation load for one model and one test load."""
    for index, base in enumerate(configuration_grid(settings)):
        for seed in settings["seeds"]:
            for val_load in LOADS:
                if val_load != load:
                    yield {"kind": "inner", "modality": name, "load": load, "candidate": index,
                           "fit_id": f"test_{load}hp/val_{val_load}hp",
                           "config": asdict(TrainingConfig(**base, seed=seed)),
                           "path": f"inner/load{load}/{name}/c{index}/s{seed}/val{val_load}"}


def outer_tasks(root, settings, name, load, inner):
    """Choose the best settings from the inner results and plan one final fit per seed."""
    candidates, selected, winning = select_configuration(inner)
    epochs = {seed: outer_refit_epochs(load, [row for row in winning if row["config"]["seed"] == seed])
              for seed in settings["seeds"]}
    write_json(root / f"selection_{name}_load{load}.json",
               {"candidates": candidates, "selected": selected, "refit_epochs": epochs})
    for seed in settings["seeds"]:
        config = next(row["config"] for row in winning if row["config"]["seed"] == seed)
        yield {"kind": "outer", "modality": name, "load": load, "candidate": selected["candidate"],
               "fit_id": f"test_{load}hp/refit", "config": config, "epochs": epochs[seed],
               "path": f"outer/load{load}/{name}/s{seed}"}


def open_run(root, settings, device):
    """Record settings, machine and file versions. Refuse to mix different versions in one folder."""
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"settings": settings, "environment": device_report(device), "labels": CLASSES,
                "source_sha256": {name: digest(ROOT / name) for name in SOURCES},
                "input_sha256": {name: digest(OUTPUT / name) for name in INPUTS}}
    path = root / "experiment.json"
    if path.is_file():
        saved = read_json(path)
        for key, value in manifest.items():
            require(saved[key] == value, f"Cannot continue with different {key}. Use a new output folder.")
    else:
        write_json(path, manifest | {"git_commit": git_head()})


def pilot(root, settings, names, device):
    """Run the first inner fit of each model and estimate the time for the full search."""
    for name in names:
        tasks = list(inner_tasks(settings, name, LOADS[0]))
        result = run_task(root, tasks[0], device)
        hours = result["wall_seconds"] * len(tasks) * len(LOADS) / 3600
        print(f"{name}: {len(result['history'])} epochs, best epoch {result['best_epoch']}. "
              f"The {len(tasks) * len(LOADS)} inner fits would take about {hours:.1f} h on {device}.", flush=True)


def run(root, settings, names, device):
    for name in names:
        for load in LOADS:
            inner = [run_task(root, task, device) for task in inner_tasks(settings, name, load)]
            for task in outer_tasks(root, settings, name, load, inner):
                run_task(root, task, device)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("stage", choices=["pilot", "run"])
    cli.add_argument("--models", nargs="+", choices=list(MODELS), default=DEFAULT_MODELS)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    cli.add_argument("--threads", type=int, default=2)
    # The defaults below are the search settings of the original experiment.
    cli.add_argument("--learning-rates", type=float, nargs="+", default=[0.001, 0.0003])
    cli.add_argument("--dropouts", type=float, nargs="+", default=[0.3, 0.5])
    cli.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    cli.add_argument("--max-epochs", type=int, default=50)
    cli.add_argument("--patience", type=int, default=10)
    args = cli.parse_args()
    settings = {"learning_rates": args.learning_rates, "dropouts": args.dropouts, "seeds": args.seeds,
                "batch_size": 64, "max_epochs": args.max_epochs, "patience": args.patience,
                "weight_decay": 0.0001, "balance": "none"}
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    root = args.output.resolve()
    open_run(root, settings, device)
    (pilot if args.stage == "pilot" else run)(root, settings, args.models, device)


if __name__ == "__main__":
    main()
