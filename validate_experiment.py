"""Validate experiment orchestration and reporting with isolated synthetic fixtures."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from audit_cuda import compare_metrics, independent_metrics
from evaluation import METRICS, generate, paired_tables
from experiment import classification_metrics, completed, inner_tasks, refit_tasks, run_task, select_configuration, write_json
from training import TrainingConfig


SETTINGS = {
    "learning_rates": [0.001, 0.0003], "dropouts": [0.3, 0.5], "seeds": [42, 123, 456],
    "batch_size": 64, "max_epochs": 50, "patience": 10, "weight_decay": 0.0001, "balance": "none",
}


class ExperimentChecks(unittest.TestCase):
    def test_search_budget_tie_break_and_duration(self):
        tasks = list(inner_tasks(SETTINGS, 0))
        self.assertEqual(len(tasks), 72)
        self.assertEqual(len({task["path"] for task in tasks}), 72)
        results = [
            dict(task=task, config=task["config"], fit_id=task["fit_id"], modality=task["modality"],
                 best_epoch={"1": 3, "2": 17, "3": 9}[task["fit_id"][-3]],
                 best_validation_recording_macro_f1=0.25)
            for task in tasks
        ]
        candidates, selected, _ = select_configuration([row for row in results if row["modality"] == "1d"])
        self.assertEqual({row["fits"] for row in candidates}, {9})
        self.assertEqual((selected["learning_rate"], selected["dropout"]), (0.0003, 0.3))
        with TemporaryDirectory() as folder:
            outer = refit_tasks(Path(folder), SETTINGS, 0, results)
        self.assertEqual(len(outer), 6)
        self.assertEqual({task["epochs"] for task in outer}, {9})

    def test_fixed_label_metrics(self):
        frame = pd.DataFrame({"class_label": [0, 1, 2, 3], "prediction": [0, 0, 0, 0]})
        result = classification_metrics(frame)
        self.assertEqual(result["accuracy"], 0.25)
        self.assertEqual(result["balanced_accuracy"], 0.25)
        self.assertAlmostEqual(result["macro_f1"], 0.1)
        self.assertEqual(np.asarray(result["confusion_matrix"]).shape, (4, 4))
        self.assertEqual(result["per_class"]["outer_race"]["recall"], 0)
        compare_metrics(independent_metrics(frame["class_label"], frame["prediction"]), result)

    def test_paired_scores_use_complete_loads_for_load_variation(self):
        rows = [
            dict(model=model, load_hp=load, level="recording", seed=seed, **dict.fromkeys(METRICS, value))
            for model, load, seed, value in [
                ("1d", 0, 42, 0.2), ("2d", 0, 42, 0.4), ("1d", 0, 123, 0.5), ("2d", 0, 123, 0.6),
                ("1d", 1, 42, 0.5), ("2d", 1, 42, 0.2), ("1d", 1, 123, 0.4),
            ]
        ]
        tables = paired_tables(pd.DataFrame(rows), [42, 123])
        self.assertEqual(len(tables["paired_per_seed"]), 3)
        self.assertEqual(tables["paired_by_load"]["paired_seeds"].tolist(), [2, 1])
        summary = tables["paired_across_loads"].iloc[0]
        self.assertAlmostEqual(summary["macro_f1_2d_minus_1d_load_mean"], 0.15)
        self.assertEqual(summary["complete_loads"], 1)

    def test_synthetic_refit_resume_and_evaluation(self):
        # Use synthetic arrays to exercise serialization, metrics, and held-out evaluation order.
        calls = []
        labels = [0, 1, 2, 3]
        generator = np.random.default_rng(42)

        def synthetic_partition(fit, partition):
            calls.append(partition)
            load = [1, 2, 3] * 4 if partition == "train" else [0] * 4
            size = len(load)
            ids = [f"{partition}{i}" for i in range(size)]
            meta = pd.DataFrame({"recording_id": ids, "window_id": [f"{i}:0" for i in ids],
                                 "motor_load_hp": load, "class_label": labels * (size // 4)})
            return meta, generator.standard_normal((size, 2048), dtype=np.float32), None

        with TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "experiment.json", {"settings": SETTINGS})
            write_json(root / "normalization.json", {"test_0hp/refit": {
                "training_recording_ids": [f"train{i}" for i in range(12)], "training_windows": 12,
            }})
            task = {"kind": "outer", "load": 0, "modality": "1d", "candidate": 0, "epochs": 1,
                    "config": asdict(TrainingConfig()), "path": "outer/load0/1d/s42"}
            with patch("experiment.load_partition", side_effect=synthetic_partition), patch("experiment.OUTPUT", root):
                row = run_task(root, task, "cpu", 2, "synthetic-fixture")
            self.assertEqual(calls, ["train", "test"])
            self.assertEqual(completed(root, task), row)
            self.assertEqual(row["latency"]["windows"], 4)
            self.assertEqual(sum(map(sum, row["recording"]["confusion_matrix"])), 4)
            checkpoint = torch.load(root / task["path"] / "final.pt", weights_only=True)
            self.assertEqual(checkpoint["task"], task)
            tables, figures = generate(root)
            self.assertEqual(len(tables["outer_metrics"]), 2)
            self.assertTrue(tables["across_loads"].empty)
            self.assertTrue((root / "report" / "confusion_matrices.png").is_file())
            self.assertTrue((root / "report" / "outer_metrics.csv").is_file())
            for figure in figures.values():
                plt.close(figure)


if __name__ == "__main__":
    unittest.main(verbosity=2)
