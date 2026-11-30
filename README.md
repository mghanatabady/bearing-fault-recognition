# Bearing-Fault-Recognition

Compare a 1D waveform CNN with a 2D spectrogram CNN on CWRU drive-end vibration at unseen motor loads. EDA, preprocessing, and both CNNs are implemented. Development smoke runs are complete. Phase 04 completed all four held-out load folds on CUDA. The evaluation notebook summarizes the completed results.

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

## CNN development

[03_CNN_1D](notebooks/03_CNN_1D.ipynb) and [04_CNN_2D](notebooks/04_CNN_2D.ipynb) demonstrate both models on the same inner split. Both models use three convolutional blocks with 32, 64 and 128 channels, batch normalization, ReLU, max pooling, global average pooling, dropout and a four-logit classifier. The 2D max-pooling stages leave three time frames before global pooling.

Run the preprocessing checks and CNN technical validation from the project root.

```powershell
.\.venv\Scripts\python.exe preprocess.py
.\.venv\Scripts\python.exe validate_cnns.py
```

Use `fit_inner` for development. Each run needs a fresh output directory. The best checkpoint and JSON training history can be stored under the ignored `results/runs/` directory.

```python
from training import TrainingConfig, fit_inner

config = TrainingConfig(seed=42, balance="recording")
result = fit_inner("test_3hp/val_2hp", "1d", "results/runs/1d-test3-val2-seed42", config)
```

Defaults are AdamW, learning rate 0.001, batch size 64, up to 50 epochs, early stopping patience 10, and dropout 0.3. Balancing modes are `none`, inverse training-window class frequency (`class`), or equal expected draw probability per training recording (`recording`). The loader reuses the preprocessing partition and its normalization statistics. Validation uses all windows in a full run. It averages window probabilities by recording and selects the first epoch with the highest recording-level macro-F1.

For each future outer fold, run all three inner validation fits per model, seed, and candidate configuration. Select configurations using inner recording-level macro-F1. For the selected configuration and seed, `outer_refit_epochs` takes the median of the three best inner epochs. Reinitialize the model, apply the existing outer-refit training statistics, and train for that fixed duration on all three source loads. Score the outer test recordings only after that fit. The current training entry point accepts only inner fit IDs.

### Technical validation results

| Model | Input | Logits | Trainable parameters |
| --- | --- | --- | ---: |
| 1D CNN | `(4, 1, 2048)` | `(4, 4)` | 36,068 |
| 2D CNN | `(4, 1, 129, 15)` | `(4, 4)` | 93,412 |

The CPU checks verified finite losses and gradients, updated weights, recording-level probability aggregation, shared IDs, and exact checkpoint and history reproducibility for two repeats per model at seed 42. The smoke run used two windows per recording from the inner fit with 0 and 1 hp for training (40 windows) and 2 hp for validation (20 windows). These runs validate implementation mechanics. Hardware and dependency changes may affect reproducibility. The 2D CNN has approximately 2.59 times as many trainable parameters as the 1D CNN. A performance difference therefore combines the input representation with a difference in model capacity.

### Fault-only sensitivity experiment

Repeat the four outer folds using only the 36 native 12 kHz fault recordings. Keep the same recording and load assignments, window boundaries, and paired inputs. Refit normalization on the fault-only training windows for each inner fit and outer refit. Use a three-logit head with remapped inner-race, ball, and outer-race labels. Match validation, model selection, and seeds across architectures and report per-load recording-level macro-F1 across the three faults. This measures whether any relative model advantage persists when every recording has the same native acquisition rate. It does not measure normal-versus-fault performance.

## Full nested experiment

See the [Phase 04 run status](results/phase04_status.md) for measured timing, tested coverage, and resume commands.

The predefined search uses AdamW, learning rates 0.001 and 0.0003, dropout 0.3 and 0.5, weight decay 0.0001, batch size 64, up to 50 epochs, patience 10, and seeds 42, 123 and 456. The full experiment uses unweighted shuffled training. Both architectures get 36 inner fits per held-out load. There are 288 planned inner fits and 24 planned refits.

Run the same seed-42 pilot for both models on the inner split with 2 and 3 hp for training and 1 hp for validation. The pilot uses learning rate 0.001 and dropout 0.3. The runner preserves these fits as part of the scheduled search when the settings and execution environment match.

```powershell
.\.venv\Scripts\python.exe experiment.py pilot
.\.venv\Scripts\python.exe experiment.py run
.\.venv\Scripts\python.exe evaluation.py
```

The runner detects CUDA when supported by the active PyTorch installation. Run `experiment.py --help` for device, CPU thread, worker, output directory, and grid options. GPU execution uses one worker. CPU execution can use multiple worker processes with a fixed thread count per process. Use distinct output directories for different PyTorch builds, devices, or settings. `--max-new-runs` stops after the requested number of additional complete fits. A subsequent `run` with the same settings skips finished fits and starts any interrupted fit again from its initial seed. Run one coordinator per output directory.

For each architecture and outer load, select the candidate with the highest mean of its nine best inner recording macro-F1 values (three folds × three seeds). Ties favor lower learning rate and then lower dropout. For each seed, the duration of the outer refit is the median of that seed's three best inner epochs. The runner fits from scratch with the stored training-only outer normalization, then loads the outer test partition after the fixed-duration fit and checkpoint write. Outer results never enter candidate or epoch selection.

The run directory stores settings, device information, Git commit and input/source fingerprints in `experiment.json`. It also stores per-fold selections, checkpoints, epoch histories, wall time, sampled process memory, per-level test metrics and predictions. Inference latency measures warmed-up, batched model forward passes without data loading or probability aggregation. CPU worker concurrency can affect timing. Default output is `results/runs/nested/`, which is ignored by Git.

[05_Evaluation](notebooks/05_Evaluation.ipynb) and `evaluation.py` generate CSV comparison tables and figures under the run's `report/` directory. The notebook opens the CUDA experiment if its pilot exists locally. Set `CWRU_RUN_DIR` before launching Jupyter to choose another run directory. The coverage table shows which runs exist. The by-load summary reports means and sample SD across seeds. The across-load summary reports the mean and sample SD of the complete load means. Seed repeats reuse recordings and overlapping windows are correlated. Window-level metrics are descriptive. The outer folds assess unseen load on the same test setup and do not establish transfer to new motors or bearing specimens. Native acquisition rate remains confounded with class. Phase 05 evaluates the fault-only sensitivity protocol in a separate run.

```powershell
.\.venv\Scripts\python.exe validate_cnns.py
.\.venv\Scripts\python.exe validate_experiment.py
```

### Independent CUDA audit and latency

Once the CUDA sweep finishes, run the independent audit and repeat latency measurements with the CUDA runner idle.

```powershell
.\.venv\Scripts\python.exe audit_cuda.py audit
.\.venv\cuda\Scripts\python.exe audit_cuda.py latency
.\.venv\Scripts\python.exe evaluation.py --output results/runs/nested-cuda
```

The audit checks all 312 checkpoints, the complete candidate and seed grid, selection decisions, refit durations, recording isolation, normalization provenance, and the prediction files. It pools window probabilities to rebuild recording predictions and derives every outer metric from a fixed-label confusion matrix. The independent results and the audit receipt are saved alongside the report.

The latency repeat uses ten warm-up passes and 30 synchronized measurements per checkpoint at batch size 64. It uses paired, full test batches already on the GPU and alternates the architecture order between repetitions. Timings cover model forward execution, including synchronization overhead. They exclude feature computation, data transfer and recording aggregation. The report gives each checkpoint's median and interquartile range, plus the median and interquartile range across checkpoint medians for each architecture. These repeated measurements supersede the latency observed during refits.

Paired tables show 2D minus 1D at each matched outer load and seed. Seed SD is computed within a load. Load SD is computed over load means. Neither repeated seed predictions nor overlapping windows increase the count of independent recordings.

## Phase 05 fault-only run

See the [sensitivity notebook](notebooks/06_Fault_Only_Sensitivity.ipynb) and [Phase 05 status](results/phase05_status.md). The run keeps the 36 native 12 kHz fault recordings, maps inner race, ball and outer race to labels 0–2, keeps the existing recording IDs and window boundaries, and fits new training-only normalization in every fold. It uses the primary hyperparameter grid, seeds, tie-breaking and refit rules. Unweighted shuffled training remains the prespecified policy. The final linear layer has three logits. All new results are under the ignored `results/runs/fault-only-cuda/` directory.

```powershell
.\.venv\Scripts\python.exe fault_only.py prepare
.\.venv\cuda\Scripts\python.exe fault_only.py pilot
.\.venv\cuda\Scripts\python.exe fault_only.py run
.\.venv\Scripts\python.exe validate_fault_only.py
.\.venv\Scripts\python.exe fault_only_report.py audit
.\.venv\cuda\Scripts\python.exe fault_only_report.py latency
.\.venv\Scripts\python.exe fault_only_report.py report
```

The runner uses a separate pilot and resumes completed full fits by matching task and input fingerprints. Run one coordinator at a time. The audit checks the primary experiment's file hashes against the pre-run inventory. The matched comparison rescores the original, unmodified four-class predictions on true-fault rows, preserving Normal predictions as errors and averaging macro metrics over three fault labels. This differs from the original four-class macro-F1. Removing the native sampling-rate contrast does not eliminate other dataset confounds, and similar averages cannot establish statistical equivalence.
