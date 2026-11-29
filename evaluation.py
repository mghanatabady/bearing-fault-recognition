"""Summarize completed CWRU experiments without imputing missing runs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cwru import CLASSES, ROOT
from models.cnn import SpectrogramCNN, WaveformCNN

METRICS = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1"]
CLASSES_IN_ORDER = list(CLASSES)
MODELS = {"1d": WaveformCNN, "2d": SpectrogramCNN}
COLORS = {"1d": "tab:blue", "2d": "tab:orange"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(root):
    experiment = read_json(root / "experiment.json")
    inner = [read_json(path) for path in sorted(root.glob("inner/**/result.json")) if not path.parent.name.startswith(".")]
    outer = [read_json(path) for path in sorted(root.glob("outer/**/result.json")) if not path.parent.name.startswith(".")]
    return experiment, inner, outer


def describe_run(run):
    task = run["task"]
    return {"model": task["modality"], "load_hp": task["load"], "seed": task["config"]["seed"],
            "candidate": task["candidate"], "learning_rate": task["config"]["learning_rate"],
            "dropout": task["config"]["dropout"], "device": run["device"], "git_commit": run["git_commit"]}


def tables(root, experiment, inner, outer):
    results = {}
    settings = experiment["settings"]
    plan = len(settings["learning_rates"]) * len(settings["dropouts"]) * len(settings["seeds"])
    progress = []
    for name in MODELS:
        for load in range(4):
            progress.append({"model": name, "load_hp": load,
                             "inner_completed": sum(run["modality"] == name and run["task"]["load"] == load for run in inner),
                             "inner_planned": 3 * plan,
                             "outer_completed": sum(run["modality"] == name and run["task"]["load"] == load for run in outer),
                             "outer_planned": len(settings["seeds"])})
    results["progress"] = pd.DataFrame(progress)
    results["inner_results"] = pd.DataFrame([
        dict(describe_run(run), fit_id=run["fit_id"], best_epoch=run["best_epoch"],
             validation_macro_f1=run["best_validation_recording_macro_f1"],
             wall_seconds=run["profile"]["wall_seconds"]) for run in inner
    ])
    results["selected_configurations"] = pd.DataFrame([
        dict(model=model, load_hp=int(path.stem.removeprefix("selection_load")), **selection["selected"],
             refit_epochs=json.dumps(selection["refit_epochs"], sort_keys=True))
        for path in sorted(root.glob("selection_load*.json")) for model, selection in read_json(path).items()
    ])
    metrics, classes, costs = [], [], []
    for run in outer:
        identity = describe_run(run)
        for level in ("recording", "window"):
            metrics.append(dict(identity, level=level, **{key: run[level][key] for key in METRICS}))
            for label, scores in run[level]["per_class"].items():
                classes.append(dict(identity, level=level, label=label, **scores))
        costs.append(dict(identity, parameters=run["parameters"], epochs=len(run["history"]),
                          training_seconds=run["training_seconds"], **run["latency"]))
    results["outer_metrics"] = pd.DataFrame(metrics)
    results["outer_per_class"] = pd.DataFrame(classes)
    results["outer_cost"] = pd.DataFrame(costs)
    results["complexity"] = pd.DataFrame([
        {"model": name, "parameters": sum(p.numel() for p in model().parameters() if p.requires_grad)}
        for name, model in MODELS.items()
    ])
    if outer:
        by_load = results["outer_metrics"].groupby(["model", "level", "load_hp"])
        means = by_load[METRICS].mean().add_suffix("_seed_mean")
        deviations = by_load[METRICS].std().add_suffix("_seed_sd")
        summaries = means.join(deviations).join(by_load.size().rename("seeds_completed"))
        summaries["seeds_planned"] = len(settings["seeds"])
        results["by_load"] = summaries.reset_index()
        complete = means.loc[summaries["seeds_completed"].eq(len(settings["seeds"]))]
        grouped = complete.groupby(["model", "level"])
        results["across_loads"] = (
            grouped.mean().add_suffix("_across_load_mean").join(grouped.std().add_suffix("_across_load_sd"))
            .join(grouped.size().rename("complete_loads")).reset_index()
        )
    return results


def curves(inner, experiment):
    """Use the same prespecified pilot fit for both learning-curve plots."""
    seed = experiment["settings"]["seeds"][0]
    runs = [run for run in inner if run["fit_id"] == "test_0hp/val_1hp"
            and run["task"]["candidate"] == 0 and run["config"]["seed"] == seed]
    if not runs:
        return {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for run in runs:
        name = run["modality"]
        history = pd.DataFrame(run["history"])
        axes[0].plot(history["epoch"], history["train_loss"], color=COLORS[name], label=f"{name} train")
        axes[0].plot(history["epoch"], history["validation_loss"], color=COLORS[name], linestyle="--", label=f"{name} validation")
        axes[1].plot(history["epoch"], history["validation_recording_macro_f1"], color=COLORS[name], label=name)
    for ax, title in zip(axes, ("Cross-entropy loss", "Validation recording macro-F1")):
        ax.set(xlabel="Epoch", title=title)
        ax.legend()
    fig.suptitle(f"Pilot learning curves · validation at 1 hp · seed {seed}")
    return {"pilot_learning_curves": fig}


def selected_curves(root, inner, outer, experiment):
    figures = {}
    seed = experiment["settings"]["seeds"][0]
    for path in sorted(root.glob("selection_load*.json")):
        load = int(path.stem.removeprefix("selection_load"))
        choices = read_json(path)
        fits = [run for run in inner if run["task"]["load"] == load and run["config"]["seed"] == seed
                and run["task"]["candidate"] == choices[run["modality"]]["selected"]["candidate"]]
        if not fits:
            continue
        figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
        validation_loads = sorted({int(run["fit_id"].split("/val_")[1].removesuffix("hp")) for run in fits})
        for col, validation_load in enumerate(validation_loads):
            suffix = f"/val_{validation_load}hp"
            for run in (row for row in fits if row["fit_id"].endswith(suffix)):
                name = run["modality"]
                history = pd.DataFrame(run["history"])
                axes[0, col].plot(history["epoch"], history["train_loss"], color=COLORS[name], label=f"{name} train")
                axes[0, col].plot(history["epoch"], history["validation_loss"], color=COLORS[name], linestyle="--", label=f"{name} val")
                axes[1, col].plot(history["epoch"], history["validation_recording_macro_f1"], color=COLORS[name], label=name)
                axes[1, col].axvline(run["best_epoch"], alpha=0.25, linestyle=":")
            axes[0, col].set(title=f"Validation load {validation_load} hp", ylabel="Loss")
            axes[1, col].set(xlabel="Epoch", ylabel="Recording macro-F1")
        for ax in axes[:, 0]:
            ax.legend()
        figure.suptitle(f"Selected configurations · outer load {load} hp · seed {seed}")
        figures[f"selected_learning_curves_load{load}"] = figure

    if outer:
        figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        for load, ax in enumerate(axes.flat):
            for run in outer:
                if run["task"]["load"] == load and run["config"]["seed"] == seed:
                    history = pd.DataFrame(run["history"])
                    ax.plot(history["epoch"], history["train_loss"], label=run["modality"])
            ax.set(title=f"Held-out load {load} hp", xlabel="Epoch", ylabel="Training loss")
            if ax.lines:
                ax.legend()
            else:
                ax.text(0.5, 0.5, "Pending", ha="center", va="center", transform=ax.transAxes)
        figure.suptitle(f"Outer refit training curves · seed {seed}")
        figures["outer_refit_learning_curves"] = figure
    return figures


def outer_figures(tables, outer):
    if not outer:
        return {}
    by_load = tables["by_load"].query("level == 'recording'")
    fig, axis = plt.subplots(layout="constrained")
    for model, group in by_load.groupby("model"):
        axis.errorbar(group["load_hp"], group["macro_f1_seed_mean"], yerr=group["macro_f1_seed_sd"],
                      marker="o", capsize=4, label=model)
    axis.set(xlabel="Held-out load (hp)", ylabel="Recording macro-F1", xticks=range(4), ylim=(0, 1.05),
             title="Available seed means and sample SD by load")
    axis.legend()
    figures = {"macro_f1_by_load": fig}

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for i, level in enumerate(("recording", "window")):
        for j, model in enumerate(MODELS):
            ax = axes[i, j]
            runs = [run for run in outer if run["modality"] == model]
            ax.set(title=f"{model} · {level} · {len(runs)} runs")
            if not runs:
                ax.text(0.5, 0.5, "Pending", ha="center", va="center", transform=ax.transAxes)
                continue
            matrix = np.sum([run[level]["confusion_matrix"] for run in runs], axis=0)
            ax.imshow(matrix, cmap="Blues")
            ax.set(xticks=range(4), yticks=range(4), xticklabels=CLASSES_IN_ORDER, yticklabels=CLASSES_IN_ORDER,
                   xlabel="Predicted class", ylabel="True class")
            ax.tick_params(axis="x", labelrotation=25)
            for (row, col), value in np.ndenumerate(matrix):
                ax.text(col, row, str(value), ha="center", va="center",
                        color="white" if value > matrix.max() / 2 else "black")
    fig.suptitle("Confusion counts pooled across available runs")
    figures["confusion_matrices"] = fig

    classes = tables["outer_per_class"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, level in zip(axes, ("recording", "window")):
        scores = classes.loc[classes["level"].eq(level)].groupby(["label", "model"])["f1"].mean()
        scores.unstack().reindex(CLASSES_IN_ORDER).plot.bar(ax=ax, rot=25)
        ax.set(title=level.capitalize(), xlabel="", ylabel="Mean per-class F1", ylim=(0, 1.05))
    figures["per_class_f1"] = fig
    return figures


def cost_figure(tables, pilot):
    complexity = tables["complexity"].set_index("model")
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    complexity["parameters"].plot.bar(ax=axes[0], rot=0, title="Trainable parameters")
    if not tables["outer_cost"].empty:
        costs = tables["outer_cost"].groupby("model")
        costs["training_seconds"].mean().plot.bar(ax=axes[1], rot=0, title="Mean outer refit time (s)")
        costs["milliseconds_per_window"].mean().plot.bar(ax=axes[2], rot=0, title="Mean batched forward ms/window")
    elif pilot:
        times = pd.Series({row["task"]["modality"]: row["mean_train_seconds"] for row in pilot["results"]})
        times.plot.bar(ax=axes[1], rot=0, title="Pilot train seconds per epoch")
        axes[2].text(0.5, 0.5, "Outer latency pending", ha="center", va="center", transform=axes[2].transAxes)
        axes[2].set_axis_off()
    return figure


def generate(root):
    experiment, inner, outer = collect(root)
    results = tables(root, experiment, inner, outer)
    pilot_path = root / "pilot.json"
    pilot = read_json(pilot_path) if pilot_path.exists() else None
    figures = curves(inner, experiment) | selected_curves(root, inner, outer, experiment) | outer_figures(results, outer)
    figures["model_cost"] = cost_figure(results, pilot)
    output = root / "report"
    output.mkdir(exist_ok=True)
    for name, frame in results.items():
        if len(frame.columns):
            frame.to_csv(output / f"{name}.csv", index=False)
    for name, fig in figures.items():
        fig.savefig(output / f"{name}.png", dpi=150)
    return results, figures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/runs/nested")
    results, _ = generate(parser.parse_args().output)
    print(results["progress"].to_string(index=False))
