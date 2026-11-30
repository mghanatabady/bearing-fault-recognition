"""Audit and report the fault-only experiment and matched primary predictions."""

import argparse
from collections import Counter
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from audit_cuda import compare_metrics, independently_select
from cwru import LOADS, require
from evaluation import METRICS, collect, cost_figure, curves, describe_run, paired_figure, paired_tables, selected_curves
from experiment import inner_tasks, read_json, write_json
from fault_only import (
    CLASSES, LABELS, MODELS, PARAMETERS, PRIMARY, PROBS, RUN, build_model, dataset, primary_inventory,
    score, to_device,
)
from training import configure_seed


def independent_score(truth, predicted, allow_normal):
    """Use a 3-by-4 matrix when Normal is an allowed prediction, never a true label."""
    truth, predicted = np.asarray(truth, dtype=int), np.asarray(predicted, dtype=int)
    width = 4 if allow_normal else 3
    require(np.isin(truth, LABELS).all() and np.isin(predicted, range(width)).all(), "Invalid metric labels")
    matrix = np.zeros((3, width), dtype=int)
    np.add.at(matrix, (truth, predicted), 1)
    support = matrix.sum(axis=1)
    require((support > 0).all(), "Missing true class")
    positive = matrix[:, :3].sum(axis=0)
    true_positive = matrix[:, :3].diagonal()
    precision = np.divide(true_positive, positive, out=np.zeros(3), where=positive > 0)
    recall = true_positive / support
    f1 = 2 * true_positive / (support + positive)
    return {
        "accuracy": float(true_positive.sum() / matrix.sum()), "balanced_accuracy": float(recall.mean()),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                             "f1": float(f1[i]), "support": int(support[i])} for name, i in CLASSES.items()},
        "confusion_matrix": matrix.tolist(), "normal_errors": int(matrix[:, 3].sum()) if allow_normal else 0,
    }


def safe_check_checkpoint(run, folder, inner):
    checkpoint = torch.load(folder / ("best.pt" if inner else "final.pt"), map_location="cpu", weights_only=True)
    model = build_model(run["modality"], run["config"]["dropout"], torch.device("cpu"))
    model.load_state_dict(checkpoint["model"], strict=True)
    require(all(torch.isfinite(t).all() for t in checkpoint["model"].values()), "Non-finite checkpoint")
    optimizer = checkpoint["optimizer"]
    require(len(optimizer["state"]) == len(list(model.parameters())) and all(
        torch.isfinite(v).all() for state in optimizer["state"].values() for v in state.values() if torch.is_tensor(v)),
        "Invalid optimizer state")
    require(all(g["lr"] == run["config"]["learning_rate"] and g["weight_decay"] == run["config"]["weight_decay"]
                for g in optimizer["param_groups"]), "Optimizer settings mismatch")
    history = run["history"]
    require(run["device"] == "cuda" and run["parameters"] == PARAMETERS[run["modality"]] and
            all(np.isfinite(value) for e in history for value in e.values()) and
            [e["epoch"] for e in history] == list(range(1, len(history)+1)), "Invalid run history")
    if inner:
        best = max(history, key=lambda row: row["validation_recording_macro_f1"])
        require(checkpoint["epoch"] == run["best_epoch"] == best["epoch"] and
                checkpoint["validation_recording_macro_f1"] == run["best_validation_recording_macro_f1"]
                == best["validation_recording_macro_f1"] and checkpoint["config"] == run["config"] and
                checkpoint["fit_id"] == run["fit_id"] and checkpoint["modality"] == run["modality"] and
                len(history) == min(run["config"]["max_epochs"], best["epoch"] + run["config"]["patience"]),
                "Checkpoint selection mismatch")
        require(all(run[key] == value for key, value in read_json(folder / "history.json").items()), "History mismatch")
    else:
        require(checkpoint["task"] == run["task"] and len(history) == run["task"]["epochs"], "Refit checkpoint mismatch")


def audit():
    torch.set_num_threads(2)
    exp, inner, outer = collect(RUN)
    seeds = exp["settings"]["seeds"]
    grid = {task["path"]: task for load in LOADS for task in inner_tasks(exp["settings"], load)}
    require(len(inner) == len(grid) == 288 and len(outer) == 24 and {a["task"]["path"]: a["task"] for a in inner} == grid,
            f"Incomplete training: {len(inner)} inner and {len(outer)} outer")
    require(Counter((x["task"]["load"], x["modality"], x["config"]["seed"]) for x in outer) ==
            {(load, model, seed): 1 for load in LOADS for model in MODELS for seed in seeds}, "Refit grid mismatch")
    for run in inner:
        safe_check_checkpoint(run, RUN / run["task"]["path"], inner=True)
    selections = {}
    for load in LOADS:
        stored = read_json(RUN / f"selection_load{load}.json")
        for model in MODELS:
            group = [r for r in inner if r["task"]["load"] == load and r["modality"] == model]
            entry = independently_select(group, seeds)
            require(entry == stored[model], "Selection mismatch")
            selections[load, model] = entry

    assignments = pd.read_csv(RUN / "data/window_assignments.csv")
    _, _, reference = collect(PRIMARY)
    reference = {(r["task"]["load"], r["modality"], r["config"]["seed"]): r for r in reference}
    combined = []
    for run in outer:
        task = run["task"]
        load, model, seed = task["load"], run["modality"], run["config"]["seed"]
        choice = selections[load, model]
        require(choice["selected"]["candidate"] == task["candidate"] and
                choice["refit_epochs"][str(seed)] == task["epochs"], "Refit rule mismatch")
        chosen_config = next(r["config"] for r in inner if r["task"]["load"] == load and r["modality"] == model
                             and r["task"]["candidate"] == task["candidate"] and r["config"]["seed"] == seed)
        require(run["config"] == task["config"] == chosen_config, "Wrong refit configuration")
        folder = RUN / task["path"]
        safe_check_checkpoint(run, folder, inner=False)
        window = pd.read_csv(folder / "window_predictions.csv")
        record = pd.read_csv(folder / "recording_predictions.csv")
        expected = assignments.loc[assignments["fit_id"].eq(run["fit_id"]) &
                                   assignments["partition"].eq("test")].reset_index(drop=True)
        pd.testing.assert_frame_equal(window[expected.columns], expected)
        probabilities = window[PROBS].to_numpy()
        require(window["window_id"].is_unique and record["recording_id"].is_unique and
                np.isfinite(probabilities).all() and (probabilities >= 0).all() and len(record) == 9,
                "Invalid saved predictions")
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(probabilities.argmax(axis=1), window["prediction"])
        group = window.astype(dict.fromkeys(PROBS, np.float32)).groupby("recording_id", sort=True)
        require(group["class_label"].nunique().eq(1).all(), "Conflicting recording labels")
        pooled = group[PROBS].mean()
        pooled["class_label"] = group["class_label"].first()
        pooled["prediction"] = pooled[PROBS].to_numpy().argmax(axis=1)
        pooled["window_count"] = group.size()
        pd.testing.assert_frame_equal(record, pooled.reset_index(), check_dtype=False, atol=1e-7, rtol=0)
        original = reference[load, model, seed]
        original_dir = PRIMARY / original["task"]["path"]
        for label, frame, id_column in [("recording", record, "recording_id"), ("window", window, "window_id")]:
            recomputed = independent_score(frame["class_label"], frame["prediction"], False)
            compare_metrics(recomputed, run[label])
            prior = pd.read_csv(original_dir / f"{label}_predictions.csv")
            prior = prior.loc[prior["class_label"].ne(0)].set_index(id_column)
            require(prior.index.is_unique and set(prior.index) == set(frame[id_column]), "Unmatched primary predictions")
            prior = prior.loc[frame[id_column]].reset_index()
            require(prior["prediction"].isin(range(4)).all(), "Unexpected primary prediction class")
            np.testing.assert_array_equal(prior["class_label"].to_numpy()-1, frame["class_label"])
            prior["class_label"] -= 1
            prior["prediction"] = (prior["prediction"] - 1) % 4
            old = independent_score(prior["class_label"], prior["prediction"], True)
            # Cross-check the fixed-fault-label scores with scikit-learn's separate implementation.
            sklearn_result = score(prior)
            if len(sklearn_result["confusion_matrix"][0]) == 3:
                sklearn_result["confusion_matrix"] = [row + [0] for row in sklearn_result["confusion_matrix"]]
            compare_metrics(old, sklearn_result)
            for experiment, metrics in [("fault_only", recomputed), ("primary_fault_subset", old)]:
                combined.append(dict(model=model, load_hp=load, seed=seed, level=label, experiment=experiment, **metrics))
    require(read_json(RUN / "primary_inventory.json") == primary_inventory(), "Primary artifact inventory changed")
    report = RUN / "report"
    report.mkdir(exist_ok=True)
    write_json(report / "independent_metrics.json", combined)
    receipt = {
        "inner_checkpoints": len(inner), "outer_checkpoints": len(outer), "prediction_file_pairs": len(outer),
        "primary_files_sha256_verified": len(read_json(RUN / "primary_inventory.json")),
        "recording_predictions": 24*9,
        "window_predictions": sum(sum(v["support"] for v in r["per_class"].values()) for r in combined
                                  if r["experiment"] == "fault_only" and r["level"] == "window"),
        "training_seconds": sum(r["training_seconds"] for r in inner+outer),
        "fit_wall_seconds": sum(r["profile"]["wall_seconds"] for r in inner+outer),
    }
    write_json(report / "audit.json", receipt)
    print(receipt, flush=True)


@torch.inference_mode()
def benchmark():
    exp, _, outer = collect(RUN)
    device = torch.device("cuda")
    require(len(outer) == 24 and torch.cuda.is_available() and
            torch.cuda.get_device_name(device) == exp["environment"]["gpu"], "Benchmark environment mismatch")
    torch.set_num_threads(exp["torch_threads"])
    configure_seed(42)
    batch_size = exp["settings"]["batch_size"]
    warmups, repetitions = 10, 30
    rows = []
    for load in LOADS:
        inputs = {}
        for key in MODELS:
            data = dataset(f"test_{load}hp/refit", "test", key)
            full = len(data) // batch_size * batch_size
            inputs[key] = [to_device(batch, device) for batch in data.features[:full].split(batch_size)]
        for seed in exp["settings"]["seeds"]:
            models = {}
            for entry in outer:
                if (entry["task"]["load"], entry["config"]["seed"]) == (load, seed):
                    key = entry["modality"]
                    model = build_model(key, entry["config"]["dropout"], device).eval()
                    saved = torch.load(RUN / entry["task"]["path"] / "final.pt", map_location="cpu", weights_only=True)
                    model.load_state_dict(saved["model"], strict=True)
                    models[key] = model
            for index in range(warmups):
                for key in MODELS:
                    models[key](inputs[key][index % len(inputs[key])])
            torch.cuda.synchronize(device)
            for index in range(repetitions):
                for key in (("1d", "2d") if index % 2 == 0 else ("2d", "1d")):
                    features = inputs[key][index % len(inputs[key])]
                    torch.cuda.synchronize(device)
                    start = perf_counter()
                    models[key](features)
                    torch.cuda.synchronize(device)
                    ms = 1000*(perf_counter()-start)
                    rows.append(dict(model=key, load_hp=load, seed=seed, batch_size=batch_size, repetition=index+1,
                                     milliseconds_per_batch=ms, milliseconds_per_window=ms/batch_size))
    report = RUN / "report"
    report.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(report / "latency_repetitions.csv", index=False)
    write_json(report / "latency_protocol.json", {"batch_size": batch_size, "warmups": warmups, "repetitions": repetitions,
        "gpu": exp["environment"]["gpu"], "scope": "Synchronized forward passes on paired, full batches already on GPU"})
    print(f"Saved {len(rows)} synchronized latency repetitions.", flush=True)


def summaries(metrics):
    group = metrics.groupby(["experiment", "model", "level", "load_hp"])[METRICS]
    seeds = group.mean().add_suffix("_seed_mean").join(group.std().add_suffix("_seed_sd")).reset_index()
    fold_group = seeds.groupby(["experiment", "model", "level"])[[f"{name}_seed_mean" for name in METRICS]]
    loads = fold_group.mean().add_suffix("_load_mean").join(fold_group.std().add_suffix("_load_sd")).reset_index()
    return seeds, loads


def report():
    exp, inner, outer = collect(RUN)
    directory = RUN / "report"
    records = read_json(directory / "independent_metrics.json")
    identifiers = ["experiment", "model", "load_hp", "seed", "level"]
    metrics = pd.DataFrame([{k: row[k] for k in identifiers+METRICS+["normal_errors"]} for row in records])
    seeds, loads = summaries(metrics)
    paired = paired_tables(metrics.loc[metrics["experiment"].eq("fault_only")], exp["settings"]["seeds"])
    tables = {"outer_metrics": metrics, "by_load": seeds, "across_loads": loads, **paired}
    tables["per_class"] = pd.DataFrame([dict({k: row[k] for k in identifiers}, label=name, **scores)
                                      for row in records for name, scores in row["per_class"].items()])
    tables["confusion"] = pd.DataFrame([dict({k: row[k] for k in identifiers}, actual=list(CLASSES)[i],
                                          predicted=(*CLASSES, "normal")[j], count=count)
                                      for row in records for (i,j), count in np.ndenumerate(row["confusion_matrix"])])
    tables["inner_results"] = pd.DataFrame([dict(describe_run(r), fit_id=r["fit_id"], best_epoch=r["best_epoch"],
                                                 validation_macro_f1=r["best_validation_recording_macro_f1"],
                                                 wall_seconds=r["profile"]["wall_seconds"]) for r in inner])
    tables["selected_configurations"] = pd.DataFrame([
        dict(model=model, load_hp=load, **entry["selected"], refit_epochs=str(entry["refit_epochs"]))
        for load in LOADS for model, entry in read_json(RUN / f"selection_load{load}.json").items()
    ])
    tables["outer_cost"] = pd.DataFrame([dict(describe_run(r), parameters=r["parameters"], epochs=len(r["history"]),
                                              training_seconds=r["training_seconds"]) for r in outer])
    tables["complexity"] = pd.DataFrame([dict(model=m, parameters=n) for m,n in PARAMETERS.items()])
    timings = pd.read_csv(directory / "latency_repetitions.csv")
    group = timings.groupby(["model","load_hp","seed"])["milliseconds_per_batch"]
    by_fit = group.agg(repetitions="size", median_ms="median", q1_ms=lambda x:x.quantile(.25),
                       q3_ms=lambda x:x.quantile(.75)).reset_index()
    require(len(by_fit) == 24 and by_fit["repetitions"].eq(30).all(), "Incomplete latency coverage")
    tables["latency_by_fit"] = by_fit
    tables["latency_summary"] = by_fit.assign(iqr=lambda x:x.q3_ms-x.q1_ms).groupby("model").agg(
        checkpoints=("median_ms","size"), median_batch_ms=("median_ms","median"),
        q1_batch_ms=("median_ms",lambda x:x.quantile(.25)), q3_batch_ms=("median_ms",lambda x:x.quantile(.75)),
        median_within_checkpoint_iqr_ms=("iqr","median")).reset_index()
    keys = ["model", "load_hp", "seed", "level"]
    old = metrics.loc[metrics["experiment"].eq("primary_fault_subset")].set_index(keys)
    new = metrics.loc[metrics["experiment"].eq("fault_only")].set_index(keys)
    tables["matched_primary_comparison"] = (
        old[METRICS+["normal_errors"]].add_prefix("primary_").join(new[METRICS].add_prefix("fault_only_"))
        .join((new[METRICS]-old[METRICS]).add_prefix("fault_only_minus_primary_")).reset_index()
    )
    primary = collect(PRIMARY)[2]
    tables["primary_four_class_context"] = pd.DataFrame([
        dict(describe_run(r), level=level, **{m:r[level][m] for m in METRICS})
        for r in primary for level in ("recording", "window")
    ])
    plots = curves(inner, exp) | selected_curves(RUN, inner, outer, exp)
    plots["paired_macro_f1"] = paired_figure(tables["paired_by_load"])
    plots["model_cost"] = cost_figure(tables, None)
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax, level in zip(axes,("recording","window")):
        for (variant,model), rows in seeds.loc[seeds["level"].eq(level)].groupby(["experiment","model"]):
            ax.errorbar(rows.load_hp, rows.macro_f1_seed_mean, yerr=rows.macro_f1_seed_sd,
                        marker="o", capsize=3, linestyle="-" if variant=="fault_only" else "--",
                        label=f"{model} {variant.replace('_',' ')}")
        ax.set(title=level.capitalize(), xlabel="Held-out load (hp)", ylabel="Fault macro-F1", xticks=range(4), ylim=(0,1.05))
    axes[1].legend(fontsize=8)
    plots["fault_macro_f1_by_load"] = fig
    fig, axes = plt.subplots(2,2,figsize=(10,8),layout="constrained")
    confusion = tables["confusion"]
    for row, level in enumerate(("recording","window")):
        for col, model in enumerate(MODELS):
            ax = axes[row,col]
            sub = confusion.query("experiment == 'fault_only' and level == @level and model == @model")
            counts = sub.pivot_table(index="actual",columns="predicted",values="count",aggfunc="sum").loc[list(CLASSES),list(CLASSES)]
            ax.imshow(counts,cmap="Blues")
            ax.set(xticks=range(3),yticks=range(3),xticklabels=list(CLASSES),yticklabels=list(CLASSES),
                   title=f"{model} {level}",xlabel="Predicted",ylabel="Actual")
            for (i,j), n in np.ndenumerate(counts.to_numpy()):
                ax.text(j,i,str(n),ha="center",va="center",color="white" if n > counts.to_numpy().max()/2 else "black")
    fig.suptitle("Confusion counts pooled across loads and seeds")
    plots["fault_confusion_matrices"] = fig
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax, level in zip(axes, ("recording","window")):
        data = tables["per_class"].query("experiment == 'fault_only' and level == @level")
        means = data.groupby(["label","model"])["f1"].mean()
        means.unstack().reindex(list(CLASSES)).plot.bar(ax=ax, rot=0)
        ax.set(title=level.capitalize(), ylabel="Mean per-class F1", xlabel="", ylim=(0,1.05))
    plots["fault_per_class_f1"] = fig
    for name, data in tables.items():
        data.to_csv(directory / f"{name}.csv", index=False)
    for name, fig in plots.items():
        fig.savefig(directory / f"{name}.png", dpi=150)
    print(f"Saved {len(tables)} tables and {len(plots)} figures in {directory}.", flush=True)
    return tables, plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "latency", "report"])
    {"audit": audit, "latency": benchmark, "report": report}[parser.parse_args().action]()


if __name__ == "__main__":
    main()
