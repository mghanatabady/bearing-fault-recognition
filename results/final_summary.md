# Final experimental summary

## Study and completion

We compared two CNNs on paired CWRU drive-end vibration inputs under four leave-one-motor-load-out folds. The primary experiment used 40 recordings and 4,643 waveform–spectrogram pairs. The fault-only experiment used 36 native 12 kHz recordings and 4,234 of the same paired windows. Each study completed 288 inner fits and 24 outer refits on the NVIDIA GeForce RTX 4060 Laptop GPU. The 624 scheduled fits exclude separate pilot-only and CPU development work. Neither additional training nor new latency measurements were performed during finalization.

## Overall results

Values are mean ± sample SD across the four held-out load means. Each load mean uses the same three seeds. The primary outcome is recording macro-F1, computed after averaging window probabilities within a recording.

| Experiment | Model | Recording macro-F1 | Window macro-F1 | Recording accuracy | Recording balanced accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Four classes | 1D | 0.9725 ± 0.0384 | 0.9483 ± 0.0626 | 0.9750 ± 0.0319 | 0.9792 ± 0.0266 |
| Four classes | 2D | 0.9722 ± 0.0390 | 0.9636 ± 0.0447 | 0.9667 ± 0.0471 | 0.9722 ± 0.0393 |
| Fault-only | 1D | 0.9429 ± 0.0220 | 0.9405 ± 0.0235 | 0.9444 ± 0.0214 | 0.9444 ± 0.0214 |
| Fault-only | 2D | 0.9534 ± 0.0461 | 0.9426 ± 0.0462 | 0.9537 ± 0.0466 | 0.9537 ± 0.0466 |

### Recording macro-F1 by held-out load

Entries are mean ± sample SD over seeds on the same held-out recordings within each load.

| Load | Four-class 1D | Four-class 2D | Fault-only 1D | Fault-only 2D |
| ---: | ---: | ---: | ---: | ---: |
| 0 hp | 0.9187 ± 0.1409 | 0.9173 ± 0.0813 | 0.9619 ± 0.0660 | 0.8897 ± 0.1084 |
| 1 hp | 1.0000 ± 0.0000 | 0.9714 ± 0.0495 | 0.9238 ± 0.0660 | 0.9619 ± 0.0660 |
| 2 hp | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9619 ± 0.0660 | 0.9619 ± 0.0660 |
| 3 hp | 0.9714 ± 0.0495 | 1.0000 ± 0.0000 | 0.9238 ± 0.0660 | 1.0000 ± 0.0000 |

Pairing architectures within each load and seed gave mean recording macro-F1 differences (2D minus 1D) of **−0.0003 ± 0.0233** for the primary experiment and **+0.0105 ± 0.0633** for the fault-only run, with sample SD across load means. The corresponding descriptive window differences were +0.0153 ± 0.0357 and +0.0022 ± 0.0558. The primary recording means are comparable under this design. Fault-only differences change direction across loads. Neither result establishes statistical equivalence.

### Matched fault comparison

Evaluate the original four-class predictions on the identical held-out fault recording and window IDs using a three-fault macro average. Preserve the original argmax. A prediction of Normal counts as an accuracy error and a false negative for the true fault class.

| Model | Level | Original predictions, matched faults | Retrained fault-only model | Original Normal errors across seed predictions |
| --- | --- | ---: | ---: | ---: |
| 1D | Recording | 0.9726 | 0.9429 | 1 |
| 1D | Window | 0.9551 | 0.9405 | 188 |
| 2D | Recording | 0.9629 | 0.9534 | 0 |
| 2D | Window | 0.9519 | 0.9426 | 2 |

The original models scored higher on the matched fault subset. The models differ in training data and label options, so the gap cannot isolate an acquisition-rate effect. The published four-class macro-F1 and the three-class sensitivity macro-F1 estimate different classification tasks.

### Computational cost

Latency is the median of checkpoint median forward times. The interval is the interquartile range across checkpoint medians. Each checkpoint used ten warm-ups and 30 synchronized measurements at batch size 64 with inputs already on GPU. Feature extraction, transfers and recording aggregation are excluded.

| Experiment | Model | Parameters | Median refit training time (s) | Median forward time (ms per batch) | Latency Q1–Q3 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Four classes | 1D | 36,068 | 3.642 | 0.744 | 0.695–1.115 |
| Four classes | 2D | 93,412 | 8.072 | 0.855 | 0.686–1.080 |
| Fault-only | 1D | 35,939 | 1.607 | 1.445 | 1.436–1.467 |
| Fault-only | 2D | 93,283 | 7.411 | 1.767 | 1.761–1.784 |

Summed fit wall times were 79.73 minutes for the primary experiment and 56.35 minutes for fault-only. Training epochs accounted for 62.27 and 49.31 minutes, respectively. The two latency benchmarks were separate sessions. Compare architectures within each benchmark.

## Scientific conclusions and limitations

- Both models recognized held-out-load recordings on the CWRU rig, including high discrimination among the three fault types acquired at a common native rate.
- The primary normal recordings were acquired at 48 kHz and all fault recordings at 12 kHz. Anti-aliasing and resampling harmonize rates while leaving possible acquisition signatures. The fault-only study addresses that contrast for the included fault labels. It leaves possibilities such as fault-size, acquisition and specimen effects.
- The 2D model has about 2.59 times the primary parameter count of the 1D model. The observed differences combine representation, capacity and other model-specific training effects.
- Each load has only 10 primary recordings, including a single normal example, or nine fault-only recordings. Overlapping windows and repeated seeds do not add independent observations. Fault configurations recur across loads on one test rig. The experiment probes transfer across load on that rig, with transfer to new motors or bearings untested.
- Similar average performance is descriptive. The study specified no equivalence margin and did not conduct an equivalence test.

## Evidence and review

The [academic asset index](academic_assets.md) links the per-class metrics, confusion matrices, costs, paired tables and plots. The [academic outlines](academic_outlines.md) map those assets into the report and presentation. The [primary run notes](phase04_status.md) and [sensitivity run notes](phase05_status.md) preserve the historical audit and training details.

Final verification passed seven automated tests and reviewed all six notebooks. The synthetic refit exercised partition ordering, serialization and evaluation with its training step stubbed out. CNN smoke-training cells and optimizer checks were left unexecuted to avoid additional fitting. Both audits reopened all 624 scheduled checkpoints, checked 48 held-out prediction file pairs and reproduced the archived metrics. Scratch preprocessing reproduced all six primary processed files byte for byte. SHA-256 before and after the review matched all 2,095 raw, processed and run files.
