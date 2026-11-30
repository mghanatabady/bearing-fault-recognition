# Phase 05 fault-only sensitivity analysis

## Technical validation

The fault-only dataset contains 36 native 12 kHz recordings at four loads, with three recordings for each fault type at each load. Checking the raw measurements reproduced all 4,234 stored fault windows and their spectrograms exactly. All 12 inner and four outer normalization configurations passed load isolation, recording isolation, class coverage, and training-scaling checks.

Both CUDA pilots used seed 42, two epochs, and two windows per recording, with 36 training and 18 validation windows. They validated three logits, finite losses and gradients, checkpoints and recording-level scoring. The pilot took 5.15 seconds for the 1D CNN and 0.15 seconds for the 2D CNN, including the first fit's CUDA startup overhead. The full three-class models have 35,939 and 93,283 trainable parameters, respectively.

## Full experiment

The full CUDA sweep is running. This summary will be updated after all 288 inner fits and 24 outer refits are audited.
