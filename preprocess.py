"""Generate and validate paired CWRU features and load-based assignments."""

import json

import numpy as np
import pandas as pd
from scipy.signal import resample_poly, stft

from cwru import CLASSES, LOADS, ROOT, inspect_recordings, require

OUTPUT = ROOT / "data/processed"
# All signals use 12 kHz. One window has 2,048 samples (about 0.17 s) and overlaps the next one by half.
TARGET_HZ = 12000
WINDOW = 2048
STRIDE = 1024
# Spectrogram settings. They give 129 frequency bins and 15 time frames per window.
NPERSEG = 256
NOVERLAP = 128
FREQUENCIES = NPERSEG // 2 + 1
FRAMES = 1 + (WINDOW - NPERSEG) // (NPERSEG - NOVERLAP)


# Turn waveform windows into log-magnitude spectrograms. The floor 1e-8 avoids log(0).
def log_stft(samples):
    _, _, spectrum = stft(
        samples, fs=TARGET_HZ, window="hann", nperseg=NPERSEG,
        noverlap=NOVERLAP, boundary=None, padded=False, axis=-1,
    )
    return np.log(np.maximum(np.abs(spectrum), 1e-8)).astype(np.float32)


# Assign whole recordings to train, validation or test by motor load.
# Windows of one recording can therefore never be in two parts of the same fit.
def recording_splits(manifest):
    rows = []
    for test_load in LOADS:
        outer_fold = f"test_{test_load}hp"
        # Three inner fits use one source load each for validation. None means the final refit on all three.
        for val_load in (*[load for load in LOADS if load != test_load], None):
            fit = "refit" if val_load is None else f"val_{val_load}hp"
            fit_id = f"{outer_fold}/{fit}"
            for row in manifest.itertuples():
                load = row.motor_load_hp
                partition = "test" if load == test_load else "validation" if load == val_load else "train"
                rows.append((outer_fold, fit_id, test_load, val_load, row.recording_id, partition))
    return pd.DataFrame(rows, columns=[
        "outer_fold", "fit_id", "test_load_hp", "validation_load_hp", "recording_id", "partition",
    ]).astype({"validation_load_hp": "Int64"})


# Cut each signal into windows and compute both inputs from the same windows.
def make_features(manifest, signals):
    metadata, waveform_blocks, spectrogram_blocks = [], [], []
    for row in manifest.itertuples():
        original = signals[row.recording_id]
        if row.sampling_rate_hz == 48000:
            # The normal recordings have 48 kHz. Reduce them to 12 kHz with an anti-aliasing filter.
            signal = resample_poly(original, up=1, down=4)
        else:
            require(row.sampling_rate_hz == TARGET_HZ, f"Unsupported rate for {row.recording_id}")
            signal = original
        blocks = np.lib.stride_tricks.sliding_window_view(signal, WINDOW)[::STRIDE].astype(np.float32)
        require(len(blocks) > 0, f"No complete window for {row.recording_id}")
        waveform_blocks.append(blocks)
        spectrogram_blocks.append(log_stft(blocks))
        for number in range(len(blocks)):
            start = number * STRIDE
            metadata.append((len(metadata), f"{row.recording_id}:{start}", row.recording_id,
                             row.class_label, row.motor_load_hp, start, start + WINDOW))
    index = pd.DataFrame(metadata, columns=[
        "array_row", "window_id", "recording_id", "class_label", "motor_load_hp", "start_sample", "stop_sample",
    ])
    return index, np.concatenate(waveform_blocks), np.concatenate(spectrogram_blocks)


# Compute the normalization of each fit from its training windows and check every split for leakage.
def fit_and_validate(assignments, waveforms, spectrograms):
    normalization = {}
    for fit_id, fit in assignments.groupby("fit_id"):
        test_load = fit["test_load_hp"].iloc[0]
        val_load = fit["validation_load_hp"].iloc[0]
        train_loads = set(LOADS) - {test_load}
        expected = {"test": {test_load}, "train": train_loads}
        if pd.notna(val_load):
            train_loads.remove(val_load)
            expected["validation"] = {val_load}
        require(set(fit["partition"]) == set(expected), f"{fit_id}: unexpected partitions")
        # No recording may appear in more than one part.
        require(fit.groupby("recording_id")["partition"].nunique().eq(1).all(), f"{fit_id}: recording overlap")
        require(fit["array_row"].is_unique and len(fit) == len(waveforms), f"{fit_id}: incomplete window assignments")
        for partition, loads in expected.items():
            subset = fit.loc[fit["partition"] == partition]
            require(set(subset["motor_load_hp"]) == loads, f"{fit_id}: load leakage in {partition}")
            require(set(subset["class_label"]) == set(CLASSES.values()), f"{fit_id}: missing class in {partition}")

        train = fit.loc[fit["partition"] == "train"]
        rows = train["array_row"].to_numpy()
        stats = {"training_recording_ids": sorted(train["recording_id"].unique()), "training_windows": len(rows)}
        for name, array in [("waveform", waveforms), ("spectrogram", spectrograms)]:
            values = array[rows]
            # Only training windows are used here. Validation and test data must not influence the scaling.
            mean, std = float(values.mean(dtype=np.float64)), float(values.std(dtype=np.float64))
            require(np.isfinite([mean, std]).all() and std > 0, f"{fit_id}: invalid {name} statistics")
            stats[name] = {"mean": mean, "std": std}
            standardized = normalize_rows(array, rows, stats[name])
            require(np.isfinite(standardized).all() and abs(standardized.mean(dtype=np.float64)) < 1e-5
                    and abs(standardized.std(dtype=np.float64) - 1) < 1e-5, f"{fit_id}: invalid training scaling")
            for partition in set(expected) - {"train"}:
                held_out_rows = fit.loc[fit["partition"] == partition, "array_row"].to_numpy()
                require(np.isfinite(normalize_rows(array, held_out_rows, stats[name])).all(),
                        f"{fit_id}: non-finite normalized {partition} {name}")
        normalization[fit_id] = stats
    return normalization


# Standardize windows: subtract the training mean and divide by the training standard deviation.
def normalize_rows(array, rows, stats):
    return (array[rows] - np.float32(stats["mean"])) / np.float32(stats["std"])


def load_partition(fit_id, partition, output=OUTPUT):
    """Return metadata and aligned, training-standardized waveform and spectrogram arrays."""
    stats = json.loads((output / "normalization.json").read_text(encoding="utf-8"))[fit_id]
    index = pd.read_csv(output / "window_assignments.csv")
    index = index.loc[index["fit_id"].eq(fit_id) & index["partition"].eq(partition)].reset_index(drop=True)
    require(not index.empty, f"{fit_id}: unknown or empty partition {partition}")
    rows = index["array_row"].to_numpy()
    waveform = np.load(output / "waveforms.npy", mmap_mode="r", allow_pickle=False)
    spectrogram = np.load(output / "spectrograms.npy", mmap_mode="r", allow_pickle=False)
    return index, normalize_rows(waveform, rows, stats["waveform"]), normalize_rows(spectrogram, rows, stats["spectrogram"])


def run():
    manifest, signals = inspect_recordings()
    # Round-trip parsing keeps the last float digit identical on every platform (the default parser differs on ARM Macs).
    recorded = pd.read_csv(ROOT / "data/recording_manifest.csv", keep_default_na=False, float_precision="round_trip")
    current = manifest.astype(object).fillna({"fault_position": "", "fault_diameter_in": ""})
    pd.testing.assert_frame_equal(recorded.astype(str), current.astype(str))
    splits = recording_splits(manifest)
    index, waveforms, spectrograms = make_features(manifest, signals)
    require(index["window_id"].is_unique, "Duplicate window IDs")
    require(index["array_row"].tolist() == list(range(len(index))), "Invalid feature row order")
    require(waveforms.shape == (len(index), WINDOW) and spectrograms.shape == (len(index), FREQUENCIES, FRAMES),
            "Incorrect paired feature shapes")
    for start in range(0, len(index), 256):
        batch = slice(start, start + 256)
        require(np.isfinite(waveforms[batch]).all() and np.isfinite(spectrograms[batch]).all(),
                "Invalid feature values")
        np.testing.assert_array_equal(log_stft(waveforms[batch]), spectrograms[batch])
    assignments = splits.merge(index, on="recording_id", validate="many_to_many")
    normalization = fit_and_validate(assignments, waveforms, spectrograms)
    require(splits["outer_fold"].nunique() == 4 and len(normalization) == 16, "Incomplete nested folds")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    splits.to_csv(OUTPUT / "recording_splits.csv", index=False)
    index.to_csv(OUTPUT / "windows.csv", index=False)
    assignments.to_csv(OUTPUT / "window_assignments.csv", index=False)
    np.save(OUTPUT / "waveforms.npy", waveforms, allow_pickle=False)
    np.save(OUTPUT / "spectrograms.npy", spectrograms, allow_pickle=False)
    (OUTPUT / "normalization.json").write_text(json.dumps(normalization, indent=2) + "\n", encoding="utf-8")

    for fit_id, fit in assignments.groupby("fit_id"):
        for partition in fit["partition"].unique():
            meta, wave, spec = load_partition(fit_id, partition)
            expected_rows = fit.loc[fit["partition"] == partition, "array_row"].to_numpy()
            np.testing.assert_array_equal(meta["array_row"], expected_rows)
            stats = normalization[fit_id]
            np.testing.assert_array_equal(wave, normalize_rows(waveforms, expected_rows, stats["waveform"]))
            np.testing.assert_array_equal(spec, normalize_rows(spectrograms, expected_rows, stats["spectrogram"]))

    print(f"Verified {len(manifest)} recordings, {len(index)} paired windows and {len(assignments)} window assignments.")
    print(f"Waveforms {waveforms.shape}. Spectrograms {spectrograms.shape}.")
    print("Passed checks for 12 nested validation fits and 4 outer refits.")
    print(index.groupby(["motor_load_hp", "class_label"]).size().unstack().to_string())


if __name__ == "__main__":
    run()
