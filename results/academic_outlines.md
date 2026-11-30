# Academic report and presentation outlines

## Report

1. **Abstract.** State the unseen-load objective, nested evaluation and two modalities. Give primary recording macro-F1 of 0.9725 and 0.9722 for 1D and 2D, and fault-only scores of 0.9429 and 0.9534.
2. **Introduction.** Motivate generalization across motor loads. Define the comparison and describe the sensitivity question about native acquisition rate.
3. **Dataset and protocol.** Introduce the 40 original recordings, the 36-fault subset, acquisition rates, matched windows and recording isolation. Explain nested model selection, refit duration, seed pairing and training-only scaling.
4. **Models.** Compare the waveform and spectrogram pipelines and classifier heads. Present parameter counts and explain that modality and capacity differ.
5. **Primary results.** Show recording macro-F1 by load first. Report the paired difference of −0.0003 with load SD 0.0233, followed by descriptive window scores, confusion matrices and per-class results.
6. **Sensitivity results.** Show fault-only results by load alongside rescored primary predictions on matched faults. Explain how the fixed three-label average handles Normal as an error and how the two task definitions differ.
7. **Computational cost and reproducibility.** Report parameter counts, refit time and synchronized GPU forward latency. Describe the saved checkpoints, independent metrics audits and separate archives.
8. **Discussion and conclusion.** Explain comparable primary recording scores, load-dependent sensitivity differences, capacity and acquisition effects, limited independent recordings and single-rig scope. Reserve claims of statistical equivalence or cross-machine transfer for a differently designed study.

## Presentation

| Slide | Story and evidence |
| --- | --- |
| 1. Research question | Can waveform and spectrogram CNNs recognize CWRU bearing faults at an unseen motor load? |
| 2. Data and leakage control | Draw the 0 to 3 hp nested split. Show 10 recordings per primary load and nine per fault-only load. Explain overlapping windows and recording grouping. |
| 3. Representation and model | Show the paired 2,048-sample waveform and 129 × 15 spectrogram. Give 36,068 and 93,412 primary parameters. |
| 4. Primary recording results | Use the per-load plot. Highlight 0.9725 versus 0.9722 and label the spread across seeds. |
| 5. Fault-only sensitivity | Use the sensitivity plot. Highlight 0.9429 versus 0.9534 and explain that the direction varies across loads. |
| 6. Matched primary comparison | Give original-on-fault recording scores of 0.9726 and 0.9629. State the treatment of Normal predictions. |
| 7. Model cost and errors | Show the cost figure and one recording confusion panel. Distinguish batched latency from model size and error rates. |
| 8. Conclusion and scope | Comparable primary recording scores, strong fault-only discrimination and no statistical equivalence claim. Scope conclusions to unseen loads on the same rig. |

Use the [figure and table index](academic_assets.md) for slide and report assets and the [final summary](final_summary.md) for numerical values and interpretation. Cite the CWRU data tables and the Smith and Randall benchmark listed in the [README](../README.md).
