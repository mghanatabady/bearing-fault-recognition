"""Create the tables and figures of the final model comparison from saved predictions. Nothing is trained here.

Several run folders can be combined, for example the original CUDA run ("1d" and "2d") and the extended run:
    python extended_report.py --runs results/runs/nested-cuda results/runs/extended

The output goes to results/figures and results/tables, which Git tracks.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, auc, precision_recall_fscore_support, roc_curve
import torch

from augmentation import augment_spectrograms, augment_waveforms
from cwru import CLASSES, LOADS, ROOT, require
from experiment import read_json
from preprocess import load_partition

# Fixed display order. A model keeps its name and place in every figure.
NAMES = {
    "1d": "1D CNN", "1d_aug": "1D CNN + augmentation",
    "2d": "2D CNN", "2d_aug": "2D CNN + augmentation",
    "resnet18": "ResNet-18", "resnet18_aug": "ResNet-18 + augmentation",
}
LABELS = list(CLASSES.values())
CLASS_NAMES = [name.replace("_", " ").capitalize() for name in CLASSES]
CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TRAIN_COLOR, VALIDATION_COLOR = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#257de0", "#0b3d78"])
LEVELS = {"recording": "recording_predictions.csv", "window": "window_predictions.csv"}
# The learning curves show one fit that was fixed in advance: test load 0 hp, validation load 1 hp, first seed.
CURVE_FIT = "test_0hp/val_1hp"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.titlesize": 10, "axes.titlelocation": "left", "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "font.size": 9, "legend.frameon": False, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "savefig.dpi": 200, "savefig.facecolor": "white",
})


def collect(roots):
    """Read every model that has all its final tests. Incomplete models are reported and left out."""
    models = {}
    for root in roots:
        seeds = read_json(root / "experiment.json")["settings"]["seeds"]
        for name in NAMES:
            folders = {(load, seed): root / f"outer/load{load}/{name}/s{seed}" for load in LOADS for seed in seeds}
            done = {key: folder for key, folder in folders.items() if (folder / "result.json").is_file()}
            if not done:
                continue
            if len(done) < len(folders):
                print(f"Left out {name} in {root.name}: only {len(done)} of {len(folders)} final tests are finished.")
                continue
            require(name not in models, f"{name} appears in more than one run folder")
            predictions = {level: pd.concat([
                pd.read_csv(folder / file).assign(load=load, seed=seed) for (load, seed), folder in done.items()
            ], ignore_index=True) for level, file in LEVELS.items()}
            models[name] = {"root": root, "seeds": seeds, "predictions": predictions,
                            "results": {key: read_json(folder / "result.json") for key, folder in done.items()}}
    require(models, "No completed model found")
    return {name: models[name] for name in NAMES if name in models}


def classification_report(models):
    """Build a precision, recall and F1 table.

    Within one seed, the four test loads together contain every recording exactly once. The scores are
    calculated per seed on all four loads and then averaged over the seeds.
    """
    rows = []
    for name, model in models.items():
        for level, frame in model["predictions"].items():
            for seed, group in frame.groupby("seed"):
                truth, predicted = group["class_label"], group["prediction"]
                p, r, f, support = precision_recall_fscore_support(truth, predicted, labels=LABELS, zero_division=0)
                lines = [(CLASS_NAMES[i], p[i], r[i], f[i], support[i]) for i in LABELS]
                lines.append(("Macro average", p.mean(), r.mean(), f.mean(), support.sum()))
                weights = support / support.sum()
                lines.append(("Weighted average", p @ weights, r @ weights, f @ weights, support.sum()))
                lines.append(("Accuracy", np.nan, np.nan, accuracy_score(truth, predicted), support.sum()))
                rows += [dict(zip(("model", "level", "seed", "class", "precision", "recall", "f1", "support"),
                                  (NAMES[name], level, seed, *line))) for line in lines]
    return (pd.DataFrame(rows).groupby(["model", "level", "class"], sort=False)
            [["precision", "recall", "f1", "support"]].mean().astype({"support": int}).reset_index())


def comparison(models):
    """Summarize each model. The main score is recording macro-F1: mean over seeds first, then over loads."""
    rows = []
    for name, model in models.items():
        scores = pd.DataFrame([
            {"load": load, "recording_macro_f1": result["recording"]["macro_f1"],
             "recording_accuracy": result["recording"]["accuracy"], "window_macro_f1": result["window"]["macro_f1"],
             "window_accuracy": result["window"]["accuracy"], "training_seconds": result["training_seconds"]}
            for (load, _), result in model["results"].items()
        ])
        by_load = scores.groupby("load").mean()
        first = next(iter(model["results"].values()))
        rows.append({
            "model": NAMES[name], **{f"load_{load}hp": by_load.loc[load, "recording_macro_f1"] for load in LOADS},
            "recording_macro_f1": by_load["recording_macro_f1"].mean(),
            "sd_over_loads": by_load["recording_macro_f1"].std(),
            "recording_accuracy": by_load["recording_accuracy"].mean(),
            "window_macro_f1": by_load["window_macro_f1"].mean(), "window_accuracy": by_load["window_accuracy"].mean(),
            "parameters": first["parameters"], "refit_seconds": scores["training_seconds"].mean(),
            "device": first["device"], "final_tests": len(scores),
        })
    return pd.DataFrame(rows)


def roc_points(model):
    """Return one ROC curve per class against the other three, from window probabilities of all final tests."""
    frame = model["predictions"]["window"]
    curves = {}
    for label, name in enumerate(CLASS_NAMES):
        false_positive, true_positive, _ = roc_curve(frame["class_label"] == label, frame[f"prob_{label}"])
        curves[name] = false_positive, true_positive, auc(false_positive, true_positive)
    return curves


def grid(rows, columns, width, height, **options):
    """Create rows x columns small charts. Width and height are the size of one chart in inches."""
    return plt.subplots(rows, columns, figsize=(width * columns, height * rows), layout="constrained",
                        squeeze=False, **options)


def curve_history(name, model):
    """Find the saved inner fit of the chosen settings for the learning curves."""
    seed = model["seeds"][0]
    candidate = model["results"][(0, seed)]["task"]["candidate"]
    path = model["root"] / f"inner/load0/{name}/c{candidate}/s{seed}/val1/result.json"
    result = read_json(path)
    require(result["fit_id"] == CURVE_FIT, "Unexpected learning-curve fit")
    return pd.DataFrame(result["history"]), result["best_epoch"]


def learning_curves(models):
    figure, axes = grid(2, len(models), 3, 2.6, sharey="row")
    for column, (name, model) in enumerate(models.items()):
        history, best = curve_history(name, model)
        for axis, measure in zip(axes[:, column], ("loss", "accuracy")):
            if f"train_{measure}" in history:
                axis.plot(history["epoch"], history[f"train_{measure}"], color=TRAIN_COLOR, label="Training")
                axis.plot(history["epoch"], history[f"validation_{measure}"], color=VALIDATION_COLOR, label="Validation")
                axis.axvline(best, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), label="Best epoch")
            else:
                axis.text(0.5, 0.5, "Not recorded in\nthe original run", ha="center", va="center",
                          color=MUTED, transform=axis.transAxes)
            axis.xaxis.get_major_locator().set_params(integer=True)
        axes[0, column].set(title=NAMES[name])
        axes[1, column].set(xlabel="Epoch")
    axes[0, 0].set_ylim(bottom=0)
    axes[1, 0].set_ylim(top=1.02)
    axes[0, 0].set_ylabel("Cross-entropy loss")
    axes[1, 0].set_ylabel("Window accuracy")
    handles, labels = next(axis.get_legend_handles_labels() for axis in axes[0])
    figure.legend(handles, labels, loc="outside lower center", ncols=3)
    figure.suptitle("Learning curves: test load 0 hp, validation load 1 hp, first seed", x=0.01, ha="left")
    return figure


def confusion_matrices(models):
    figure, axes = grid(2, len(models), 3, 3)
    for column, (name, model) in enumerate(models.items()):
        for row, (level, frame) in enumerate(model["predictions"].items()):
            axis = axes[row, column]
            counts = pd.crosstab(frame["class_label"], frame["prediction"]).reindex(
                index=LABELS, columns=LABELS, fill_value=0).to_numpy()
            # Color shows the share of the true class, because the classes have different sizes.
            share = counts / counts.sum(axis=1, keepdims=True)
            axis.imshow(share, cmap=BLUES, vmin=0, vmax=1)
            for (i, j), count in np.ndenumerate(counts):
                axis.text(j, i, f"{count:,}", ha="center", va="center", color="white" if share[i, j] > 0.45 else INK)
            axis.grid(False)
            axis.set_xticks(range(4), CLASS_NAMES, rotation=35, ha="right")
            axis.set_yticks(range(4), CLASS_NAMES if column == 0 else [])
            axis.set(title=f"{NAMES[name]}\n{level.capitalize()}s", xlabel="Predicted class" if row else "")
        axes[0, 0].set_ylabel("True class")
        axes[1, 0].set_ylabel("True class")
    figure.suptitle("Confusion matrices: counts added over four test loads and all seeds", x=0.01, ha="left")
    return figure


def roc_figure(models):
    columns = min(len(models), 3)
    figure, axes = grid(-(-len(models) // columns), columns, 3.4, 3.4)
    for axis in axes.flat[len(models):]:
        axis.set_axis_off()
    for axis, (name, model) in zip(axes.flat, models.items()):
        axis.plot([0, 1], [0, 1], color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)))
        for (label, (x, y, area)), color in zip(roc_points(model).items(), CLASS_COLORS):
            axis.plot(x, y, color=color, label=f"{label} (AUC {area:.3f})")
        axis.set(title=NAMES[name], xlabel="False positive rate", ylabel="True positive rate",
                 xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), aspect="equal")
        axis.legend(loc="lower right", fontsize=8)
    figure.suptitle("ROC curves: each class against the rest, window level", x=0.01, ha="left")
    return figure


def comparison_figure(table):
    """Draw one row per model: a light dot for each test load and a dark dot for the mean."""
    figure, axis = plt.subplots(figsize=(7, 0.55 * len(table) + 1.6), layout="constrained")
    loads = table[[f"load_{load}hp" for load in LOADS]].to_numpy()
    rows = np.arange(len(table))
    axis.hlines(rows, loads.min(axis=1), loads.max(axis=1), color=GRID, linewidth=2)
    axis.scatter(loads, np.repeat(rows[:, None], len(LOADS), axis=1), s=45, color="#a9cdf5", edgecolor="white",
                 linewidth=1.2, zorder=2, label="One test load (mean of seeds)")
    axis.scatter(table["recording_macro_f1"], rows, s=95, color="#257de0", edgecolor="white", linewidth=1.5,
                 zorder=3, label="Mean of the four loads")
    for row, value in zip(rows, table["recording_macro_f1"]):
        axis.annotate(f"{value:.3f}", (value, row), xytext=(0, 9), textcoords="offset points", ha="center")
    axis.set(yticks=rows, yticklabels=table["model"], xlabel="Recording macro-F1",
             title="Model comparison on unseen motor loads", ylim=(len(table) - 0.5, -0.6))
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    figure.legend(loc="outside lower center", ncols=2)
    return figure


def augmentation_figure():
    """Show one training window of each fault class before and after augmentation."""
    index, waveforms, spectrograms = load_partition("test_0hp/refit", "train")
    rows = [int(index.index[index["class_label"] == label][5]) for label in LABELS[1:]]
    generator = torch.Generator().manual_seed(42)
    waves = torch.from_numpy(waveforms[rows]).unsqueeze(1)
    images = torch.from_numpy(spectrograms[rows]).unsqueeze(1)
    columns = [("Waveform", waves), ("Shifted, with noise", augment_waveforms(waves, generator)),
               ("Spectrogram", images), ("Masked", augment_spectrograms(images, generator))]
    figure, axes = plt.subplots(len(rows), 4, figsize=(11, 6.2), layout="constrained", sharex="col")
    for column, (title, batch) in enumerate(columns):
        axes[0, column].set_title(title)
        for axis, row, sample in zip(axes[:, column], range(len(rows)), batch[:, 0].numpy()):
            if column < 2:
                # Milliseconds on the horizontal axis: 12,000 samples per second.
                axis.plot(np.arange(sample.size) / 12, sample, color="#257de0", linewidth=0.6)
                limit = 1.1 * max(float(b[row].abs().max()) for _, b in columns[:2])
                axis.set_ylim(-limit, limit)
            else:
                # The color range leaves out the weakest and strongest 2%, so the bands stay visible.
                low, high = np.percentile(images[row].numpy(), (2, 98))
                axis.imshow(sample, origin="lower", aspect="auto", interpolation="nearest", cmap=BLUES,
                            extent=(0, 2048 / 12, 0, 6), vmin=low, vmax=high)
                axis.grid(False)
        axes[-1, column].set_xlabel("Time (ms)")
    for row, name in enumerate(CLASS_NAMES[1:]):
        axes[row, 0].set_ylabel(f"{name}\nAmplitude (standardized)")
        axes[row, 2].set_ylabel("Frequency (kHz)")
    figure.suptitle("Data augmentation, applied to training data only", x=0.01, ha="left")
    return figure


def markdown_table(frame, decimals=4):
    def show(value):
        if isinstance(value, float):
            return "" if np.isnan(value) else f"{value:.{decimals}f}"
        return f"{value:,}" if isinstance(value, (int, np.integer)) else str(value)

    lines = ["| " + " | ".join(column.replace("_", " ").capitalize() for column in frame.columns) + " |",
             "|" + " --- |" * len(frame.columns)]
    lines += ["| " + " | ".join(show(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def generate(roots, export):
    models = collect(roots)
    report, table = classification_report(models), comparison(models)
    areas = pd.DataFrame([{"model": NAMES[name], "class": label, "auc": area}
                          for name, model in models.items() for label, (_, _, area) in roc_points(model).items()])
    figures = {"learning_curves": learning_curves(models), "confusion_matrices": confusion_matrices(models),
               "roc_curves": roc_figure(models), "model_comparison": comparison_figure(table),
               "augmentation_examples": augmentation_figure()}
    (export / "figures").mkdir(parents=True, exist_ok=True)
    (export / "tables").mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(export / f"figures/{name}.png")
        plt.close(figure)
    for name, frame in {"classification_report": report, "model_comparison": table, "roc_auc": areas}.items():
        frame.to_csv(export / f"tables/{name}.csv", index=False, float_format="%.6f")
    sections = ["# Classification report", "Scores are calculated per seed over all four test loads and then averaged "
                "over the seeds. Support is the number of recordings or windows per seed. Windows overlap, so the "
                "recording table is the main result."]
    for (model, level), group in report.groupby(["model", "level"], sort=False):
        sections += [f"## {model}: {level} level", markdown_table(group.drop(columns=["model", "level"]))]
    (export / "tables/classification_report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    # Training times stay in the CSV file only. They depend on the machine and on what else it was doing.
    short = table.drop(columns=["recording_accuracy", "refit_seconds", "device", "final_tests"])
    (export / "tables/model_comparison.md").write_text(
        "# Model comparison\n\nThe main score is recording macro-F1, averaged over seeds and then over the four "
        "unseen loads.\n\n" + markdown_table(short) + "\n", encoding="utf-8")
    return table


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--runs", type=Path, nargs="+", default=[ROOT / "results/runs/extended"])
    cli.add_argument("--export", type=Path, default=ROOT / "results")
    args = cli.parse_args()
    print(generate([path.resolve() for path in args.runs], args.export).to_string(index=False))
