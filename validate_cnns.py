"""Run technical CNN validation using only inner development data."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from training import (
    MODELS, TrainingConfig, aggregate_recordings, configure_seed, development_data, fit_inner,
    outer_refit_epochs, training_loader,
)

FIT_ID = "test_3hp/val_2hp"


def check_aggregation():
    predictions = aggregate_recordings(
        np.array([[0.51, 0.49, 0, 0], [0.51, 0.49, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]),
        [1, 1, 1, 2], ["A", "A", "A", "B"], ["A:0", "A:1", "A:2", "B:0"],
    )
    assert predictions["prediction"].tolist() == [1, 2]
    assert predictions["window_count"].tolist() == [3, 1]
    np.testing.assert_allclose(predictions["prob_1"], [0.66, 0])
    try:
        aggregate_recordings(np.full((2, 4), 0.25), [0, 0], ["A", "A"], ["A:0", "A:0"])
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate predictions were accepted")


def check_model(modality, train):
    configure_seed(42)
    model = MODELS[modality]()
    inputs = train.features[:4]
    expected_input = (4, 1, 2048) if modality == "1d" else (4, 1, 129, 15)
    assert tuple(inputs.shape) == expected_input
    with torch.no_grad():
        feature_shape = tuple(model.features(inputs).shape)
    assert feature_shape == ((4, 128, 32) if modality == "1d" else (4, 128, 16, 3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    logits = model(inputs)
    assert logits.shape == (4, 4) and torch.isfinite(logits).all()
    loss = torch.nn.functional.cross_entropy(logits, train.labels[:4])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert any(p.grad.count_nonzero() > 0 for p in model.parameters())
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert any(not torch.equal(previous, parameter) for previous, parameter in zip(before, model.parameters()))
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{modality}: {expected_input} -> {tuple(logits.shape)}, feature map {feature_shape}, "
          f"{parameters:,} trainable parameters. Forward, finite gradients and optimizer update passed.")


def main():
    torch.set_num_threads(2)
    check_aggregation()
    config = TrainingConfig(max_epochs=2, patience=1, seed=42, balance="recording", windows_per_recording=2)
    full_config = asdict(TrainingConfig())
    refit_inputs = [{"fit_id": f"test_3hp/val_{load}hp", "modality": "1d", "config": full_config, "best_epoch": epoch}
                    for load, epoch in enumerate([12, 3, 8])]
    assert outer_refit_epochs(3, refit_inputs) == 8
    fit_signature = None
    for modality in MODELS:
        train, validation = development_data(FIT_ID, modality, config.windows_per_recording)
        signature = (train.window_ids, validation.window_ids, train.recording_ids, validation.recording_ids)
        if fit_signature is not None:
            assert signature == fit_signature
        fit_signature = signature
        assert (len(train), len(validation)) == (40, 20)
        assert len(set(train.recording_ids)) == 20 and len(set(validation.recording_ids)) == 10
        check_model(modality, train)
        _, class_weights = training_loader(train, TrainingConfig(balance="class"), torch.device("cpu"))
        assert class_weights[0] > class_weights[1] and torch.isfinite(class_weights).all()
        loader, _ = training_loader(train, config, torch.device("cpu"))
        for (_, group) in train.metadata.groupby("recording_id"):
            torch.testing.assert_close(loader.sampler.weights[group.index].sum(), torch.tensor(1.0, dtype=torch.float64))

        with TemporaryDirectory() as temp:
            first, repeat = Path(temp) / "first", Path(temp) / "repeat"
            result = fit_inner(FIT_ID, modality, first, config)
            assert result == fit_inner(FIT_ID, modality, repeat, config)
            checkpoint = torch.load(first / "best.pt", map_location="cpu", weights_only=True)
            duplicate = torch.load(repeat / "best.pt", map_location="cpu", weights_only=True)
            assert checkpoint["epoch"] == result["best_epoch"]
            assert result["best_validation_recording_macro_f1"] == max(
                epoch["validation_recording_macro_f1"] for epoch in result["history"])
            for name, tensor in checkpoint["model"].items():
                torch.testing.assert_close(tensor, duplicate["model"][name], rtol=0, atol=0)
            print(f"{modality}: reproducible CPU smoke run, {len(train)} train / {len(validation)} validation windows. "
                  f"History: {result['history']}")
    print("Recording-probability aggregation, balance policies, shared window IDs and refit epoch selection passed.")


if __name__ == "__main__":
    main()
