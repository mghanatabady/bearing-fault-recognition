"""Technical checks for sensitivity labels, partitions and prediction scoring."""

import unittest

import numpy as np
import pandas as pd
import torch

from audit_cuda import compare_metrics
from experiment import inner_tasks, read_json, completed
from fault_only import CLASSES, MODELS, PARAMETERS, RUN, aggregate, build_model, dataset, score
from fault_only_report import independent_score


class FaultOnlyChecks(unittest.TestCase):
    def test_normal_predictions_count_as_errors(self):
        frame = pd.DataFrame({"class_label": [0, 0, 1, 2], "prediction": [0, 3, 1, 2]})
        result = independent_score(frame["class_label"], frame["prediction"], True)
        self.assertEqual(result["confusion_matrix"], [[1, 0, 0, 1], [0,1,0,0], [0,0,1,0]])
        self.assertEqual(result["normal_errors"], 1)
        self.assertAlmostEqual(result["macro_f1"], (2/3+1+1)/3)
        self.assertAlmostEqual(result["balanced_accuracy"], (0.5+1+1)/3)
        self.assertAlmostEqual(result["accuracy"], 0.75)
        compare_metrics(result, score(frame))

    def test_three_logits_and_paired_dataset(self):
        torch.set_num_threads(2)
        data = {key: dataset("test_0hp/val_1hp", "train", key, limit=2) for key in MODELS}
        self.assertEqual(data["1d"].window_ids, data["2d"].window_ids)
        self.assertEqual(len(data["1d"]), 36)
        self.assertEqual(set(data["1d"].labels.tolist()), set(CLASSES.values()))
        for name, partition in data.items():
            model = build_model(name, 0.3, torch.device("cpu"))
            self.assertEqual(sum(p.numel() for p in model.parameters()), PARAMETERS[name])
            logits = model(partition.features[:4])
            self.assertEqual(logits.shape, (4,3))
            loss = torch.nn.functional.cross_entropy(logits, partition.labels[:4])
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_recording_pooling_and_three_class_metrics(self):
        frame = pd.DataFrame({"window_id": ["a1","a2","b1","c1"], "recording_id": ["a","a","b","c"],
                              "class_label": [0,0,1,2], "prob_0": [.8,.4,0,0],
                              "prob_1": [.2,0,1,0], "prob_2": [0,.6,0,1]})
        pooled = aggregate(frame)
        np.testing.assert_allclose(pooled["prob_0"], [.6,0,0])
        compare_metrics(independent_score(pooled["class_label"],pooled["prediction"],False), score(pooled))
        experiment = read_json(RUN / "experiment.json")
        self.assertEqual(len(list(inner_tasks(experiment["settings"], 0))), 72)
        for item in read_json(RUN / "pilot.json")["results"]:
            self.assertIsNotNone(completed(RUN, item["task"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
