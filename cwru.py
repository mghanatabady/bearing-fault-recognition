"""Read the documented 40-recording subset and verify its drive-end signals."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
# The four classes and the numbers that the networks predict.
CLASSES = {"normal": 0, "inner_race": 1, "ball": 2, "outer_race": 3}
# Motor loads in horsepower. Each one is held out once as the unseen test load.
LOADS = tuple(range(4))
CWRU = "https://engineering.case.edu/bearingdatacenter/"
BENCHMARK = "https://doi.org/10.1016/j.ymssp.2015.04.021"
# Each tuple lists the official numeric MAT file IDs at 0, 1, 2 and 3 hp.
SERIES = {
    "Normal": (97, 98, 99, 100),
    "IR007": (105, 106, 107, 108),
    "B007": (118, 119, 120, 121),
    "OR007@6": (130, 131, 132, 133),
    "IR014": (169, 170, 171, 172),
    "B014": (185, 186, 187, 188),
    "OR014@6": (197, 198, 199, 200),
    "IR021": (209, 210, 211, 212),
    "B021": (222, 223, 224, 225),
    "OR021@6": (234, 235, 236, 237),
}
NOMINAL_RPM = (1797, 1772, 1750, 1730)


def require(condition, message):
    if not condition:
        raise ValueError(message)


# Describe all 40 recordings: class, load, fault size, sampling rate and the name of the signal in the file.
def catalog():
    for series, file_ids in SERIES.items():
        for load, file_id in enumerate(file_ids):
            name = f"{series}_{load}"
            normal = series == "Normal"
            fault = (
                "normal" if normal else
                {"IR": "inner_race", "OR": "outer_race", "B": "ball"}[series[:1] if series.startswith("B") else series[:2]]
            )
            # CWRU names each signal after its file number, for example X097_DE_time (DE = drive end).
            prefix = f"X{file_id:03d}"
            yield {
                "recording_id": prefix,
                "file_path": f"data/raw/{name}.mat",
                "signal_key": f"{prefix}_DE_time",
                "motor_load_hp": load,
                "nominal_rpm": NOMINAL_RPM[load],
                "fault_type": fault,
                "fault_diameter_in": None if normal else int(series.split("@")[0][-3:]) / 1000,
                "fault_position": "6:00" if fault == "outer_race" else None,
                "sampling_rate_hz": 48000 if normal else 12000,
                "sampling_rate_source": BENCHMARK if normal else CWRU + "12k-drive-end-bearing-fault-data",
                "class_label": CLASSES[fault],
                "metadata_source": CWRU + ("normal-baseline-data" if normal else "12k-drive-end-bearing-fault-data"),
                "download_url": f"https://engineering.case.edu/sites/default/files/{file_id}.mat",
            }


# Load every recording and stop if a file is missing, damaged, duplicated or not as documented.
def inspect_recordings():
    rows = list(catalog())
    expected = {ROOT / row["file_path"] for row in rows}
    actual = set((ROOT / "data/raw").glob("*.mat"))
    require(expected == actual, f"MAT inventory mismatch. Missing: {expected - actual}. Extra: {actual - expected}")
    signals = {}
    hashes = set()
    for row in rows:
        identifier = row["recording_id"]
        key = row["signal_key"]
        rpm_key = f"{identifier}RPM"
        mat = loadmat(ROOT / row["file_path"], variable_names=[key, rpm_key])
        require(key in mat, f"{identifier}: missing {key}")
        signal = np.asarray(mat[key]).squeeze()
        require(signal.ndim == 1 and signal.size >= 2048 and np.isrealobj(signal)
                and np.issubdtype(signal.dtype, np.number), f"{identifier}: invalid signal shape or type")
        invalid = int(np.count_nonzero(~np.isfinite(signal)))
        require(not invalid and np.ptp(signal) > 0, f"{identifier}: {invalid} non-finite values or constant signal")
        # The hash identifies the signal, so the same recording cannot enter the dataset twice.
        digest = sha256(signal.astype("<f8", copy=False).tobytes()).hexdigest()
        require(digest not in hashes, f"{identifier}: duplicate drive-end signal")
        hashes.add(digest)
        rpm = float(mat[rpm_key].item()) if rpm_key in mat else row["nominal_rpm"]
        require(np.isfinite(rpm) and abs(rpm - row["nominal_rpm"]) <= 15,
                f"{identifier}: RPM differs from official approximate speed")
        # A wrong sampling rate would give an impossible duration.
        duration = signal.size / row["sampling_rate_hz"]
        require(4 <= duration <= 12, f"{identifier}: unexpected duration for documented rate")
        row.update(rpm=rpm, rpm_source="MAT" if rpm_key in mat else "CWRU table",
                   number_of_samples=signal.size, duration_seconds=duration,
                   nonfinite_samples=invalid, signal_sha256=digest)
        signals[identifier] = signal
    manifest = pd.DataFrame(rows).sort_values(["motor_load_hp", "class_label", "fault_diameter_in"])
    return manifest.reset_index(drop=True), signals
