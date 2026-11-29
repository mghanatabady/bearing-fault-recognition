# Bearing-Fault-Recognition

Compare a 1D waveform CNN with a 2D spectrogram CNN on CWRU drive-end vibration at unseen motor loads. EDA and preprocessing are implemented. CNN implementation and training are pending.

## Setup

From the project root in PowerShell, create the virtual environment if needed and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place the 40 original MAT files in `data/raw/` using the names in [the recording manifest](data/recording_manifest.csv). The manifest includes the official download URL for each file. Run preprocessing and its checks from the project root.

```powershell
.\.venv\Scripts\python.exe preprocess.py
```

To run [01_EDA](notebooks/01_EDA.ipynb) and [02_Preprocessing](notebooks/02_Preprocessing.ipynb) interactively, install and launch JupyterLab in the same environment.

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab
.\.venv\Scripts\python.exe -m jupyterlab
```

## Dataset and sampling rates

- At each of 0, 1, 2 and 3 hp, the subset contains one normal recording and three recordings each for inner-race, ball and outer-race faults. The fault diameters are 0.007, 0.014 and 0.021 inches. Outer-race faults use the 6 o’clock position as labeled in the fault table. [CWRU normal table](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) · [CWRU 12 kHz drive-end fault table](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data)
- The fault files are documented at 12 kHz. The CWRU normal table lists load, approximate RPM and file links. The 48 kHz rate for its four file IDs (97–100) comes from Table A1 of the Smith and Randall benchmark. MAT vectors supply sample counts without a timestamp series for independently measuring the rate. The loader checks duration against the documented rate and checks signal key, shape, finiteness, variation and duplicate signal hashes. [CWRU file guide](https://engineering.case.edu/bearingdatacenter/download-data-file) · [Smith and Randall benchmark](https://doi.org/10.1016/j.ymssp.2015.04.021)
- Use the drive-end signal that matches the official numeric file ID. In particular, `Normal_2.mat` contains both `X098_DE_time` and `X099_DE_time`. The manifest selects `X099_DE_time`. RPM comes from the matching MAT field where available and from the CWRU approximate RPM table for X098 and X099. The manifest preserves both the nominal RPM and the provenance of the selected RPM.

## Preprocessing and folds

1. Assign entire recordings to folds. Each of four outer folds reserves one load for testing. Each of three inner fits reserves one of the remaining loads for validation and trains on the other two. The outer refit uses all three source loads for training. The outer test assignment is recorded in inner fits to audit isolation. Use it for scoring only after refitting.
2. Resample the four 48 kHz signals to 12 kHz with a fixed polyphase anti-aliasing filter. Extract complete 2,048-sample windows with a 1,024-sample stride. Start and stop indices refer to the 12 kHz signal, with an exclusive stop. Drop incomplete tails.
3. Derive the waveform and spectrogram from the same samples. The STFT uses a 256-sample Hann segment, 128 samples of overlap, and no padding or boundary extension. Store the natural log of magnitudes floored at `1e-8` with axes ordered by frequency and time.
4. Fit one scalar mean and population standard deviation per input modality and per fit, weighting each training window equally. Apply the corresponding training statistics to each partition. Store one unnormalized copy of each feature array and use `load_partition(fit_id, partition)` to apply normalization as the arrays are loaded. Its return values are metadata, waveform array, and spectrogram array in matching row order.

The ignored `data/processed/` directory holds the two feature arrays, `windows.csv`, `recording_splits.csv`, `window_assignments.csv`, and `normalization.json`. The assignment CSV links each window ID and array row to its recording, label, outer fold, fit and partition. Here is an example for later training code.

```python
from preprocess import load_partition

metadata, waveform, spectrogram = load_partition("test_3hp/val_2hp", "train")
```

## Validation results

- Verified 40 selected signals with unique hashes and zero non-finite raw samples. Fault recordings run 10.11–10.24 seconds. Baselines run 5.08–10.12 seconds.
- Generated 4,643 aligned pairs. Waveform shape is `(4643, 2048)` and spectrogram shape is `(4643, 129, 15)`. The 16 fits contain 74,288 window assignments in total.
- Checked recording isolation, held-out and validation load isolation, class coverage, feature finiteness, training normalization, and waveform-to-STFT alignment. Verified that the saved feature arrays and assignments load in matching order with the intended training statistics.

## Limitations

The labels describe seeded faults on one test rig. Fault configurations recur across loads, so the experiment estimates transfer across load on this setup. There is only one normal recording per held-out load and overlapping windows from a recording are correlated. Use recording-level macro-F1 as the primary comparison metric. Native sample rate is confounded with class in this subset. Resampling harmonizes the frequency grid, but acquisition and filter differences may still leave class cues. [CWRU experiment overview](https://engineering.case.edu/bearingdatacenter/welcome)
