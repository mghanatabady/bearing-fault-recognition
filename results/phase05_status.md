# Phase 05 fault-only sensitivity analysis

## Technical validation

The fault-only dataset contains 36 native 12 kHz recordings at four loads, with three recordings for each fault type at each load. Checking the raw measurements reproduced all 4,234 stored fault windows and their spectrograms exactly. All 12 inner and four outer normalization configurations passed load isolation, recording isolation, class coverage, and training-scaling checks.

Both CUDA pilots used seed 42, two epochs, and two windows per recording, with 36 training and 18 validation windows. They validated three logits, finite losses and gradients, checkpoints and recording-level scoring. The pilot took 5.15 seconds for the 1D CNN and 0.15 seconds for the 2D CNN, including the first fit's CUDA startup overhead. The full three-class models have 35,939 and 93,283 trainable parameters, respectively.

## Full experiment

All **288 inner fits and 24 outer refits** completed on the NVIDIA GeForce RTX 4060 Laptop GPU.
Training took 56.45 minutes from the start of the run log to the last completed fit. Summed fit wall time was 56.35 minutes, with 49.31 minutes in training epochs.

| Held-out load | 1D recording macro-F1 | 2D recording macro-F1 | 1D window macro-F1 | 2D window macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0 hp | 0.9619 ± 0.0660 | 0.8897 ± 0.1084 | 0.9487 ± 0.0572 | 0.8801 ± 0.0771 |
| 1 hp | 0.9238 ± 0.0660 | 0.9619 ± 0.0660 | 0.9154 ± 0.0503 | 0.9424 ± 0.0257 |
| 2 hp | 0.9619 ± 0.0660 | 0.9619 ± 0.0660 | 0.9691 ± 0.0534 | 0.9578 ± 0.0609 |
| 3 hp | 0.9238 ± 0.0660 | 1.0000 ± 0.0000 | 0.9286 ± 0.0575 | 0.9903 ± 0.0085 |

The load rows report mean and sample SD across the three seeds on the same nine held-out recordings.

| Model | Recording macro-F1 | Window macro-F1 | Recording accuracy | Recording balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| 1D CNN | 0.9429 ± 0.0220 | 0.9405 ± 0.0235 | 0.9444 ± 0.0214 | 0.9444 ± 0.0214 |
| 2D CNN | 0.9534 ± 0.0461 | 0.9426 ± 0.0462 | 0.9537 ± 0.0466 | 0.9537 ± 0.0466 |

The second table reports mean and sample SD across the four load means. Seed repeats share recordings and overlapping windows are descriptive.
The mean paired recording macro-F1 difference (2D minus 1D) was 0.0105 ± 0.0633 across loads.
The mean paired window macro-F1 difference (2D minus 1D) was 0.0022 ± 0.0558 across loads.

## Matched comparison with the primary run

| Model and level | Original four-class macro-F1 | Original predictions on matched faults | Fault-only model on same faults | Original Normal errors |
| --- | ---: | ---: | ---: | ---: |
| 1D recording | 0.9725 | 0.9726 | 0.9429 | 1 |
| 1D window | 0.9483 | 0.9551 | 0.9405 | 188 |
| 2D recording | 0.9722 | 0.9629 | 0.9534 | 0 |
| 2D window | 0.9636 | 0.9519 | 0.9426 | 2 |

Four-class and three-class macro-F1 describe different classification problems. The matched comparison uses the same held-out fault recording/window IDs and the original argmax. Normal remains an accuracy error and a false negative for its true fault label. Macro precision, recall and F1 average the fixed three fault labels. Normal can still be predicted by the primary model. Error counts pool seed predictions and do not count distinct recordings.

## Training and inference costs

| Model | Parameters | Median outer refit time (s) | Median forward ms per batch | Q1 to Q3 of checkpoint medians (ms) | Median within-checkpoint IQR (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1D CNN | 35,939 | 1.607 | 1.445 | 1.436 to 1.467 | 0.009 |
| 2D CNN | 93,283 | 7.411 | 1.767 | 1.761 to 1.784 | 0.007 |

The latency benchmark used ten warm-ups and 30 synchronized forward passes per final checkpoint at batch size 64. Inputs were already on the GPU.

## Checks and limitations

The audit opened 312 full-fit checkpoints and verified 24 prediction-file pairs with 216 recording and 25,404 window predictions. Independent metric recomputation matched all saved outer metrics. The SHA-256 inventory matched all 1,006 primary files.
Data, class-coverage, integration and fixed-seed CNN checks passed. The completed runner resumed with zero new fits. The sensitivity notebook executed end to end.

The experiment removes the native acquisition-rate contrast between normal and fault data by studying fault types only. Other potential confounds remain, including fault sizes and repeated fault configurations on the same rig. The result does not establish transfer to different motors or bearing specimens, or statistical equivalence between architectures.

The full tables and figures are under `results/runs/fault-only-cuda/report/`. They include per-seed and per-load results, configuration selections, per-class scores, confusion matrices, paired differences and matched primary comparisons.
