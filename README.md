# Bearing-Fault-Recognition

Compare a 1D waveform CNN with a 2D spectrogram CNN on CWRU drive-end bearing vibration. Hold out one of the four motor loads per evaluation fold and keep every window from a recording in the same split.

## Project layout

- `data/raw/` contains the 40 original CWRU MATLAB files, with 10 recordings per load.
- `data/processed/` holds generated manifests, splits, and derived data.
- `notebooks/` contains starter notebooks for exploration, preprocessing, training, and evaluation.
- `models/` holds saved model checkpoints.
- `results/` holds metrics, figures, and comparisons.

For the 2 hp normal recording, read `X099_DE_time` from `data/raw/Normal_2.mat`.

## Setup

From the project root in PowerShell, create the virtual environment if needed and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

To open the notebooks in JupyterLab, install and launch it in the same environment.

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab
.\.venv\Scripts\python.exe -m jupyterlab
```
