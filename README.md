# Bearing-Fault-Recognition

This project compares a 1D CNN on vibration waveforms with a 2D CNN on log-magnitude spectrograms for bearing fault recognition at unseen motor loads. The completed CWRU study contains **624 scheduled CUDA fits** across a four-class primary experiment and a three-class fault-only sensitivity experiment. Each experiment has 288 inner fits and 24 outer refits. Separate development and pilot-only fits are excluded from that count.

[Final results](results/final_summary.md) · [Figure and table index](results/academic_assets.md) · [Report and presentation outlines](results/academic_outlines.md) · [Kaggle evaluation notebook](https://www.kaggle.com/code/mostafaghanat/bearing-fault-recognition-cnn-evaluation) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25534972)

[![DOI](https://zenodo.org/badge/github/1501259278.svg)](https://doi.org/10.5281/zenodo.25534972)

## Final Phase II proposal

The official proposal is [`Pattern_Recognition_Phase_II_Proposal_Final.pdf`](doc/Pattern_Recognition_Phase_II_Proposal_Final.pdf). The source document is [`UE Model Template_MS thesis_Proj1_ proposal_final.docx`](doc/UE%20Model%20Template_MS%20thesis_Proj1_%20proposal_final.docx).

## Front-end demonstration

Live version: <https://bearing-fault-recognition.streamlit.app/>

The project includes a four-tab, inference-only Streamlit research dashboard in `app.py`. It automatically loads the verified bundled 2D CNN checkpoint, includes a CWRU sample, accepts custom `.mat` files, displays waveform, FFT and spectrogram views, and exposes committed performance, comparison and methodology artifacts. It does not retrain models or modify the dataset. Other architectures remain in the experiment artifacts but are not exposed without matching verified deployment checkpoints.

Install the requirements and launch it from the project root:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The prediction tab uses one 2D CNN from the primary experiment (seed 42). It was trained without augmentation on the recordings at 1, 2 and 3 hp. `checkpoints/cnn_2d_normalization.json` holds the mean and standard deviation of its training windows. The example recording is `IR007_0.mat`, an inner-race fault at 0 hp, a load the model did not see during training. For the recordings of this project, choose 48,000 Hz for the four normal files and 12,000 Hz for the fault files. This is a research demonstration, not a certified diagnostic system.

## Dataset and features

The [recording manifest](data/recording_manifest.csv) identifies 40 drive-end signals at 0, 1, 2 and 3 hp. Each load has one normal recording and three recordings apiece for inner-race, ball and outer-race faults. Fault diameters are 0.007, 0.014 and 0.021 inches. The outer-race faults are at the 6 o'clock position. The four normal files were acquired at 48 kHz and the 36 fault files at 12 kHz. The primary pipeline resamples the normal signals to 12 kHz using polyphase anti-aliasing. `Normal_2.mat` uses `X099_DE_time`. [CWRU normal data](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) · [CWRU 12 kHz drive-end data](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data) · [Smith and Randall benchmark, Table A1](https://doi.org/10.1016/j.ymssp.2015.04.021)

Extract complete 2,048-sample windows with stride 1,024. Compute a Hann STFT with segments of 256 samples and 128 samples of overlap, no padding, and a natural-log magnitude floor of `1e-8`. A single set of boundaries produces both the waveform and the 129 × 15 spectrogram. Fit one mean and population standard deviation per modality using training windows only. The primary run contains 4,643 paired windows. The sensitivity run retains 4,234 pairs from the 36 native 12 kHz fault recordings, preserves their boundaries and recording IDs, and refits normalization for each training split.

## Models and evaluation

| Model | Input | Four-class parameters | Three-class parameters |
| --- | --- | ---: | ---: |
| 1D waveform CNN | 1 × 2,048 | 36,068 | 35,939 |
| 2D spectrogram CNN | 1 × 129 × 15 | 93,412 | 93,283 |

Both networks use three convolutional blocks with 32, 64 and 128 channels, batch normalization, ReLU and max pooling, followed by global average pooling, dropout and a linear classifier. The sensitivity run replaces the four-output classifier with a three-output classifier.

Each outer fold holds out one motor load. Within that fold, each of the three source loads serves once as validation, with whole recordings kept in a single partition. Both architectures use seeds 42, 123 and 456, AdamW, learning rates 0.001 and 0.0003, dropout 0.3 and 0.5, weight decay 0.0001, batch size 64, unweighted shuffled training, up to 50 epochs and patience 10. Select the candidate with the highest mean best inner recording macro-F1 over three folds and three seeds. Ties favor lower learning rate, then lower dropout. Refit from scratch on all source loads for the seed-specific median of the three best inner epochs. Score the outer recordings after the refit.

The primary metric is recording macro-F1, using the class with the highest mean window probability per recording. Macro metrics use the fixed labels for each experiment. Average the three seed scores within each load and give the four load means equal weight. Report seed variability within each load and load variability across the four load means.

| Experiment | 1D recording macro-F1 | 2D recording macro-F1 | 1D window macro-F1 | 2D window macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Four-class primary | 0.9725 | 0.9722 | 0.9483 | 0.9636 |
| Three-class fault-only | 0.9429 | 0.9534 | 0.9405 | 0.9426 |

Primary recording performance was comparable. The paired mean 2D-minus-1D difference was −0.0003 (load SD 0.0233). The fault-only difference was +0.0105 (load SD 0.0633). These are descriptive comparisons. Statistical equivalence would require an equivalence margin and an appropriate study. On matched fault recordings, the original predictions scored 0.9726 (1D) and 0.9629 (2D), averaging the three fault labels and counting any retained Normal prediction as an error. These matched scores answer a different question from the published four-class macro-F1.

## Extended study: data augmentation and transfer learning

The extended study adds two questions to the comparison: does data augmentation help on unseen loads, and is a pretrained network better than a small CNN trained from scratch? It uses the same folds, seeds, search grid, early stopping and refit rule as the primary experiment.

| Part | What it does | File |
| --- | --- | --- |
| Waveform augmentation | Random circular time shift of up to 512 samples and weak Gaussian noise (5% of the standard deviation of the window) | `augmentation.py` |
| Spectrogram augmentation | Hides one random band of up to 12 frequency bins and one block of up to 2 time frames | `augmentation.py` |
| Image resizing | Resizes the normalized 129 × 15 spectrogram to 224 × 224 and copies it to three channels | `models/transfer.py` |
| Transfer learning | ResNet-18 pretrained on ImageNet, with a new four-class output layer. All 11,178,564 parameters are fine-tuned. | `models/transfer.py` |
| Training | Nested experiment with loss and accuracy for every epoch | `extended_experiment.py` |
| Report | Classification report, learning curves, confusion matrices, ROC curves and model comparison | `extended_report.py` |
| Checks | Tests on synthetic data, without a download | `validate_extended.py` |

Augmentation is applied to training batches only. Validation and test windows are never changed. Spectrograms are not flipped or rotated, because the vertical axis is frequency.

The available models are `1d`, `2d`, `resnet18`, `1d_aug`, `2d_aug` and `resnet18_aug`. The default is the three models with augmentation, because the primary experiment already covers `1d` and `2d`. The script uses CUDA, Apple MPS or the CPU, whichever is available.

```bash
python validate_extended.py
python extended_experiment.py pilot
python extended_experiment.py run
python extended_report.py --runs results/runs/nested-cuda results/runs/extended
```

The first ResNet-18 fit downloads the ImageNet weights from PyTorch (about 45 MB). A stopped run continues where it left off when the same command is started again. The report accepts one or more run folders. It writes the figures to `results/figures` and the tables to `results/tables`, and Git tracks both folders.

### Results of the extended study

| Model | Recording macro-F1 (mean ± SD over loads) | Window macro-F1 | Wrong recording predictions | Parameters |
| --- | ---: | ---: | ---: | ---: |
| 1D CNN + augmentation | 0.9569 ± 0.0499 | 0.9472 | 5 of 120 | 36,068 |
| 2D CNN + augmentation | 0.9857 ± 0.0286 | 0.9668 | 2 of 120 | 93,412 |
| ResNet-18 + augmentation | 0.9929 ± 0.0143 | 0.9886 | 1 of 120 | 11,178,564 |

The 120 predictions are 40 recordings tested with three seeds. The full tables are in [results/tables](results/tables/model_comparison.md) and the figures in `results/figures`.

![Model comparison](results/figures/model_comparison.png)

- ResNet-18 has the highest mean score, but only one error fewer than the 2D CNN. The difference is too small to call one of them better.
- Augmentation changed the two small CNNs in different directions. Without it, the 1D CNN reached 0.9725 and the 2D CNN 0.9722 in the primary experiment. Those runs used a different device.
- ResNet-18 was trained with augmentation only, so its result does not show how much augmentation helped it.
- All four ResNet-18 settings reached a validation score of 1.0 on every fold. The tie rule chose the settings, and the final fits used one epoch.

Accuracy curves exist for the extended runs only. The primary runs saved loss and macro-F1 for each epoch, but not accuracy.

## Limits

- Native sample rate is confounded with class in the primary subset. Resampling harmonizes the output rate while leaving possible acquisition cues. The fault-only analysis addresses the native-rate contrast among its included examples and leaves other acquisition, fault-size and specimen confounds possible.
- The 2D CNN has about 2.59 times the primary parameter count of the 1D CNN. The comparison changes both representation and capacity.
- Each held-out load has 10 recordings in the primary study, including one normal, and nine recordings in the sensitivity study. Windows overlap and seed repeats reuse recordings. Neither adds independent observations. Recurring fault configurations and a single test rig restrict the evidence to unseen loads on that rig.

## Reproduce and review

From the project root in PowerShell, use Python 3.12. The original CUDA runs used PyTorch 2.6.0+cu124 on an RTX 4060 Laptop GPU. Each run records its environment, inputs and source fingerprints in `experiment.json`, with package versions or the historical run details under the archived directories and [Phase 04](results/phase04_status.md) and [Phase 05](results/phase05_status.md) notes.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install nbclient ipykernel
.\.venv\Scripts\python.exe verify_final.py
```

The final verifier requires the local raw, processed and run archives. It audits without fitting and checks that archive bytes remain unchanged. [01 EDA](notebooks/01_EDA.ipynb), [02 preprocessing](notebooks/02_Preprocessing.ipynb), [03 1D CNN](notebooks/03_CNN_1D.ipynb) and [04 2D CNN](notebooks/04_CNN_2D.ipynb) document the pipeline. [05 primary evaluation](notebooks/05_Evaluation.ipynb) and [06 sensitivity analysis](notebooks/06_Fault_Only_Sensitivity.ipynb) present the saved results. Notebook 02 regenerates processed files, notebooks 03 and 04 include optional development training cells, and notebook 05 regenerates its report files when run normally.

For reproduction from raw data, use a separate checkout or workspace. Retrieve the named MAT files and signal keys from the manifest. The following commands assume a `.venv/cuda` environment with the recorded CUDA build and project dependencies. The first two training commands produce the primary artifacts needed by Phase 05. Use the original CUDA settings to reproduce the run configuration.

```powershell
python -m venv .venv/cuda
.\.venv\cuda\Scripts\python.exe -m pip install 'torch==2.6.0+cu124' 'torchvision==0.21.0+cu124' --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple
.\.venv\cuda\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python.exe preprocess.py
.\.venv\cuda\Scripts\python.exe experiment.py pilot --device cuda --output results/runs/nested-cuda --threads 2
.\.venv\cuda\Scripts\python.exe experiment.py run --device cuda --output results/runs/nested-cuda --threads 2
.\.venv\Scripts\python.exe audit_cuda.py audit
.\.venv\cuda\Scripts\python.exe audit_cuda.py latency
.\.venv\Scripts\python.exe evaluation.py --output results/runs/nested-cuda

.\.venv\Scripts\python.exe fault_only.py prepare
.\.venv\cuda\Scripts\python.exe fault_only.py pilot
.\.venv\cuda\Scripts\python.exe fault_only.py run
.\.venv\Scripts\python.exe fault_only_report.py audit
.\.venv\cuda\Scripts\python.exe fault_only_report.py latency
.\.venv\Scripts\python.exe fault_only_report.py report
```

Run one coordinator per output directory. The runners reuse completed fits with matching settings and fingerprints. Git tracks code, the small recording manifest, notebooks and documentation. Raw data, processed arrays, checkpoints and run reports remain in the local archive.

## License

The code is released under the [MIT License](LICENSE). The CWRU recordings, including the example in `sample_data`, come from the Case Western Reserve University Bearing Data Center and are not covered by this license.
