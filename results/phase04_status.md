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

### Completed held-out load

The CUDA run completed **72 of 288 inner fits** and **6 of 24 outer refits**, covering 0 hp with all three seeds.
The timed training epochs total 13.27 minutes. The summed serial fit wall time, including validation and inference, is 17.00 minutes.
At that rate, the three remaining loads would take about 51 additional minutes. This estimate depends on the number of epochs selected by validation.

| Model | Learning rate | Dropout | Refit epochs (seeds 42, 123, 456) | Recording macro-F1 mean ± seed SD | Window macro-F1 mean ± seed SD |
| --- | ---: | ---: | --- | ---: | ---: |
| 1D CNN | 0.0003 | 0.3 | 3, 3, 3 | 0.9187 ± 0.1409 | 0.8625 ± 0.1466 |
| 2D CNN | 0.0003 | 0.3 | 5, 3, 4 | 0.9173 ± 0.0813 | 0.8997 ± 0.0473 |

The mean and sample SD above describe seed variation on the same 10 recordings. Variation across held-out loads requires additional completed folds.
The CUDA report includes the confusion matrices, per-class metrics, latency and refit time. Each refit exported predictions for 10 recordings and 1,116 windows.
The 1D seed-42 forward latency was 0.217 ms/window, versus 0.027–0.038 ms/window in its other two seeds. Treat latency comparisons from this one fold as preliminary.
All 78 CUDA checkpoints were loaded and checked. The outer metrics and probability aggregation were independently recomputed from the six saved prediction pairs.

Resume the CUDA sweep from the project root.

```powershell
.\.venv\cuda\Scripts\python.exe experiment.py run --device cuda --output results/runs/nested-cuda --threads 2
.\.venv\Scripts\python.exe evaluation.py --output results/runs/nested-cuda
```

## Validation

- The existing leakage and alignment checks passed for 40 recordings, 4,643 paired windows, 12 inner splits, and four planned outer refits.
- CNN shapes, finite gradients, weight updates, recording aggregation, and fixed-seed CPU repeatability passed.
- All three experiment integration checks passed. The outer test path and report generation were exercised with isolated synthetic fixtures.
- The evaluation notebook executed using the actual CUDA results and generated seven figures, including the pilot and selected learning curves, 0 hp results, confusion matrices, per-class F1, and model cost.
