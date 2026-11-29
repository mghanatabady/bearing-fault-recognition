# Phase 04 run status

## CPU experiment

The CPU experiment used PyTorch 2.15.0+cpu on an Intel Core i9-14900HX with two PyTorch threads per fit. It completed 6 of 288 inner fits and 0 of 24 outer refits. The six completed fits cover both architectures across the three inner validation loads for the 0 hp outer fold, learning rate 0.001, dropout 0.3 and seed 42. No outer test scores are available for this experiment.

| Inner validation load | 1D best epoch | 1D validation recording macro-F1 | 2D best epoch | 2D validation recording macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 hp (pilot) | 2 | 1.000 | 5 | 1.000 |
| 2 hp | 2 | 1.000 | 3 | 1.000 |
| 3 hp | 3 | 1.000 | 2 | 1.000 |

| Pilot measurement | 1D CNN | 2D CNN |
| --- | ---: | ---: |
| Epochs run | 12 | 15 |
| Mean training seconds per epoch | 6.45 | 7.18 |
| Mean validation seconds per epoch | 1.46 | 1.11 |
| Elapsed fit seconds | 97.02 | 125.02 |
| Sampled peak process RSS (MiB) | 540 | 525 |

Both pilots produced finite losses and validation scores, a readable best checkpoint, and a complete structured history. The six CPU fits accumulated 851.04 training seconds and 1,031.45 fit wall-seconds including validation and overhead. The four post-pilot fits ran concurrently, so the latter figure sums per-fit times. These are development scores on the selected CWRU setup. They do not establish comparative performance on unseen loads.

Run data and generated tables are under `results/runs/nested/`. Resume the same CPU experiment from the project root.

```powershell
.\.venv\Scripts\python.exe experiment.py run --threads 2 --workers 4
.\.venv\Scripts\python.exe evaluation.py
```

## CUDA experiment

An isolated PyTorch 2.6.0+cu124 environment runs on the NVIDIA GeForce RTX 4060 Laptop GPU with 8 GiB of VRAM. The CUDA run uses a separate output directory and repeats the pilot before the full search.

| Pilot measurement | 1D CNN | 2D CNN |
| --- | ---: | ---: |
| Epochs run | 12 | 16 |
| Best epoch | 2 | 6 |
| Best inner validation recording macro-F1 | 1.000 | 1.000 |
| Mean training seconds per epoch | 0.442 | 0.531 |
| Mean validation seconds per epoch | 0.076 | 0.087 |
| Elapsed fit seconds | 9.34 | 10.25 |
| Sampled peak process RSS (MiB) | 1,177 | 1,236 |
| Peak allocated CUDA memory (MiB) | 147 | 144 |

### Completed nested experiment

All **288 inner fits and 24 outer refits** completed on CUDA. The resume reused the 72 inner fits and six refits from the 0 hp fold.
The resumed segment took about 63.05 minutes from log creation to the last finished fit. Across the full CUDA experiment, training epochs total 62.27 minutes and serial fit wall time totals 79.73 minutes.

| Held-out load | 1D recording macro-F1 | 2D recording macro-F1 | 1D window macro-F1 | 2D window macro-F1 | Paired recording macro-F1 (2D minus 1D) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 hp | 0.9187 ± 0.1409 | 0.9173 ± 0.0813 | 0.8625 ± 0.1466 | 0.8997 ± 0.0473 | -0.0014 ± 0.2160 |
| 1 hp | 1.0000 ± 0.0000 | 0.9714 ± 0.0495 | 0.9893 ± 0.0185 | 0.9654 ± 0.0500 | -0.0286 ± 0.0495 |
| 2 hp | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9950 ± 0.0058 | 0.0000 ± 0.0000 |
| 3 hp | 0.9714 ± 0.0495 | 1.0000 ± 0.0000 | 0.9415 ± 0.0259 | 0.9941 ± 0.0072 | 0.0286 ± 0.0495 |

Each row gives the mean and sample SD over the three seeds. Seeds reuse the same 10 recordings per load. Window metrics are descriptive because windows overlap.

| Model | Recording macro-F1 | Window macro-F1 | Recording accuracy | Recording balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| 1D CNN | 0.9725 ± 0.0384 | 0.9483 ± 0.0626 | 0.9750 ± 0.0319 | 0.9792 ± 0.0266 |
| 2D CNN | 0.9722 ± 0.0390 | 0.9636 ± 0.0447 | 0.9667 ± 0.0471 | 0.9722 ± 0.0393 |

The second table shows the mean and sample SD across the four load means, with equal weight per load.
The paired recording difference across loads was -0.0003 ± 0.0233 and the paired window difference was 0.0153 ± 0.0357. The paired results are descriptive.

| Model | Parameters | Median refit training time (s) | Median forward time per 64-window batch (ms) | Q1–Q3 of checkpoint medians (ms) | Median within-checkpoint IQR (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1D CNN | 36,068 | 3.642 | 0.744 | 0.695–1.115 | 0.074 |
| 2D CNN | 93,412 | 8.072 | 0.855 | 0.686–1.080 | 0.086 |

The 2D CNN has 2.59 times as many trainable parameters as the 1D CNN. Latency uses ten warm-ups and 30 synchronized, forward-only measurements per checkpoint. It excludes feature computation and transfer.

The audit verified 312 checkpoints, 24 window and recording prediction-file pairs, 240 recording predictions and 27,858 window predictions. It independently reproduced all outer metrics and checked fold selection and refit durations.

The full CUDA report is under `results/runs/nested-cuda/report/`. It includes per-class metrics and confusion matrices at both levels, per-seed scores, selected hyperparameters and refit epochs, and latency repetitions. CPU experiments remain in a separate directory.

The normal recordings were acquired at 48 kHz and the fault recordings at 12 kHz. Resampling may leave acquisition cues associated with class. These folds measure transfer to unseen loads on the CWRU test rig. Transfer to entirely new motors or bearing specimens remains untested.

Verify the completed CUDA run without retraining, then regenerate the report from the project root.

```powershell
.\.venv\cuda\Scripts\python.exe experiment.py run --device cuda --output results/runs/nested-cuda --threads 2 --max-new-runs 0
.\.venv\Scripts\python.exe evaluation.py --output results/runs/nested-cuda
```

## Validation

- The existing leakage and alignment checks passed for 40 recordings, 4,643 paired windows, 12 inner splits, and four planned outer refits.
- CNN shapes, finite gradients, weight updates, recording aggregation, and fixed-seed CPU repeatability passed.
- All four experiment integration checks passed. The outer test path and report generation were exercised with isolated synthetic fixtures.
- The evaluation notebook executed using the actual CUDA results and generated eleven figures, including the pilot and selected learning curves, results across all four loads, confusion matrices, per-class F1, paired differences, and model cost.
