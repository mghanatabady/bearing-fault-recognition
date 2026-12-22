"""Check the extended study without training on real data and without downloading pretrained weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from augmentation import MAX_FREQUENCY_BINS, MAX_TIME_FRAMES, augment_spectrograms, augment_waveforms
import extended_experiment
from extended_experiment import MODELS, ModelSpec, forward, inner_tasks, outer_tasks, predict, run, train_epoch
from extended_report import classification_report, collect, comparison, roc_points
from experiment import write_json
from models.transfer import IMAGE_SIZE, ResNet18Transfer, to_image
from training import BearingWindows, TrainingConfig, configure_seed, training_loader

CPU = torch.device("cpu")
SETTINGS = {"learning_rates": [0.001, 0.0003], "dropouts": [0.3, 0.5], "seeds": [42, 123, 456],
            "batch_size": 64, "max_epochs": 50, "patience": 10, "weight_decay": 0.0001, "balance": "none"}


def synthetic_windows(loads, features="1d"):
    """Create two windows for one recording of every class at every load."""
    rows = [(f"L{load}C{label}", f"L{load}C{label}:{start}", label, load)
            for load in loads for label in range(4) for start in (0, 1024)]
    meta = pd.DataFrame(rows, columns=["recording_id", "window_id", "class_label", "motor_load_hp"])
    shape = (2048,) if features == "1d" else (129, 15)
    values = np.random.default_rng(0).standard_normal((len(meta), *shape), dtype=np.float32)
    return BearingWindows(meta, values)


class AugmentationChecks(unittest.TestCase):
    def test_waveforms_are_shifted_and_slightly_noisy(self):
        batch = torch.randn(16, 1, 2048, generator=torch.Generator().manual_seed(0))
        original = batch.clone()
        result = augment_waveforms(batch, torch.Generator().manual_seed(42))
        self.assertEqual(result.shape, batch.shape)
        self.assertTrue(torch.equal(batch, original), "The input batch was changed")
        self.assertFalse(torch.allclose(result, batch))
        self.assertTrue(torch.equal(result, augment_waveforms(batch, torch.Generator().manual_seed(42))))
        with patch("augmentation.NOISE_LEVEL", 0.0):
            shifted = augment_waveforms(batch, torch.Generator().manual_seed(42))
        # Without noise, the same samples are present in another position.
        torch.testing.assert_close(shifted.sort(dim=2).values, batch.sort(dim=2).values, rtol=0, atol=0)
        relative_noise = (result - shifted).std(dim=2) / batch.std(dim=2)
        self.assertTrue(bool(((relative_noise > 0.045) & (relative_noise < 0.055)).all()))

    def test_spectrogram_masks_stay_small(self):
        batch = torch.ones(500, 1, 129, 15)
        hidden = augment_spectrograms(batch, torch.Generator().manual_seed(42)).eq(0)[:, 0]
        # A fully hidden row is a frequency mask. A fully hidden column is a time mask.
        bins, frames = hidden.all(dim=2).sum(dim=1), hidden.all(dim=1).sum(dim=1)
        self.assertEqual((int(bins.min()), int(bins.max())), (0, MAX_FREQUENCY_BINS))
        self.assertEqual((int(frames.min()), int(frames.max())), (0, MAX_TIME_FRAMES))
        self.assertTrue(torch.equal(hidden.sum(dim=(1, 2)), 15 * bins + 129 * frames - bins * frames))
        self.assertTrue(bool(batch.eq(1).all()), "The input batch was changed")

    def test_only_training_batches_are_augmented(self):
        calls = []

        def counted(batch, generator):
            calls.append(len(batch))
            return augment_waveforms(batch, generator)

        data = synthetic_windows([0, 1, 2])
        spec = ModelSpec(MODELS["1d"].build, "1d", counted)
        configure_seed(42)
        model = spec.build(0.3)
        loader, _ = training_loader(data, TrainingConfig(), CPU)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        loss, accuracy = train_epoch(model, loader, optimizer, spec, torch.Generator().manual_seed(42), CPU)
        self.assertEqual(sum(calls), len(data))
        self.assertTrue(np.isfinite(loss) and 0 <= accuracy <= 1)
        calls.clear()
        _, windows, recordings = predict(model, data, spec, 64, CPU)
        self.assertEqual((calls, len(windows), len(recordings)), ([], 24, 12))


class TransferChecks(unittest.TestCase):
    def test_resize_and_output(self):
        configure_seed(42)
        batch = torch.randn(2, 1, 129, 15)
        image = to_image(batch)
        self.assertEqual(tuple(image.shape), (2, 3, IMAGE_SIZE, IMAGE_SIZE))
        self.assertTrue(torch.equal(image[:, 0], image[:, 2]))
        model = ResNet18Transfer(0.3, pretrained=False)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 11_178_564)
        logits = forward(model, batch, MODELS["resnet18_aug"], CPU)
        self.assertEqual((tuple(logits.shape), logits.dtype), ((2, 4), torch.float32))
        logits.sum().backward()
        # Every layer receives a gradient, so the whole network is fine-tuned.
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()))


class ProtocolChecks(unittest.TestCase):
    def test_same_search_as_the_original_experiment(self):
        from experiment import inner_tasks as original_tasks
        for load in range(4):
            original = {(t["fit_id"], t["candidate"], str(t["config"])) for t in original_tasks(SETTINGS, load)}
            extended = {(t["fit_id"], t["candidate"], str(t["config"])) for t in inner_tasks(SETTINGS, "2d_aug", load)}
            self.assertEqual(original, extended)
            self.assertEqual(len(extended), 36)

    def test_selection_and_refit_length(self):
        inner = [{"task": task, "config": task["config"], "fit_id": task["fit_id"], "modality": task["modality"],
                  "best_epoch": {"1": 3, "2": 17, "3": 9}[task["fit_id"][-3]],
                  "best_validation_recording_macro_f1": 0.25} for task in inner_tasks(SETTINGS, "1d_aug", 0)]
        with TemporaryDirectory() as folder:
            tasks = list(outer_tasks(Path(folder), SETTINGS, "1d_aug", 0, inner))
        self.assertEqual([task["config"]["seed"] for task in tasks], [42, 123, 456])
        # All settings tie here. The lower learning rate wins first, then the lower dropout.
        self.assertEqual({(t["config"]["learning_rate"], t["config"]["dropout"], t["epochs"]) for t in tasks},
                         {(0.0003, 0.3, 9)})

    def test_complete_run_resume_and_report(self):
        loaded = []

        def development(fit_id, features):
            test, val = int(fit_id[5]), int(fit_id[-3])
            loaded.append(("development", test))
            return (synthetic_windows([x for x in range(4) if x not in (test, val)], features),
                    synthetic_windows([val], features))

        def refit(fit_id, partition, features, load):
            loaded.append((partition, load))
            return synthetic_windows([load] if partition == "test" else [x for x in range(4) if x != load], features)

        settings = SETTINGS | {"learning_rates": [0.001], "dropouts": [0.3], "seeds": [42], "max_epochs": 1}
        with TemporaryDirectory() as folder, patch.object(extended_experiment, "development_data", development), \
                patch.object(extended_experiment, "refit_dataset", refit):
            root = Path(folder)
            write_json(root / "experiment.json", {"settings": settings})
            run(root, settings, ["1d_aug", "2d_aug"], CPU)
            # For every load: three inner fits, then the refit, and the test data last.
            self.assertEqual([kind for kind, _ in loaded[:5]], ["development"] * 3 + ["train", "test"])
            loaded.clear()
            run(root, settings, ["1d_aug", "2d_aug"], CPU)
            self.assertEqual(loaded, [], "Finished fits were trained again")
            models = collect([root])
            report, table = classification_report(models), comparison(models)
        self.assertEqual(table["final_tests"].tolist(), [4, 4])
        self.assertEqual(len(report), 2 * 2 * 7)
        self.assertEqual(set(report.query("level == 'recording' and `class` == 'Accuracy'")["support"]), {16})
        self.assertTrue(all(0 <= area <= 1 for _, _, area in roc_points(models["1d_aug"]).values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
