# Classification report

Scores are calculated per seed over all four test loads and then averaged over the seeds. Support is the number of recordings or windows per seed. Windows overlap, so the recording table is the main result.

## 1D CNN + augmentation: recording level

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Normal | 0.9333 | 1.0000 | 0.9630 | 4 |
| Inner race | 0.9444 | 0.9167 | 0.9300 | 12 |
| Ball | 0.9487 | 1.0000 | 0.9733 | 12 |
| Outer race | 1.0000 | 0.9444 | 0.9697 | 12 |
| Macro average | 0.9566 | 0.9653 | 0.9590 | 40 |
| Weighted average | 0.9613 | 0.9583 | 0.9582 | 40 |
| Accuracy |  |  | 0.9583 | 40 |

## 1D CNN + augmentation: window level

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Normal | 0.8862 | 1.0000 | 0.9368 | 409 |
| Inner race | 0.9583 | 0.9031 | 0.9294 | 1,410 |
| Ball | 0.9420 | 1.0000 | 0.9699 | 1,411 |
| Outer race | 0.9930 | 0.9472 | 0.9691 | 1,413 |
| Macro average | 0.9449 | 0.9626 | 0.9513 | 4,643 |
| Weighted average | 0.9575 | 0.9545 | 0.9545 | 4,643 |
| Accuracy |  |  | 0.9545 | 4,643 |

## 2D CNN + augmentation: recording level

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Normal | 1.0000 | 1.0000 | 1.0000 | 4 |
| Inner race | 0.9487 | 1.0000 | 0.9733 | 12 |
| Ball | 1.0000 | 0.9722 | 0.9855 | 12 |
| Outer race | 1.0000 | 0.9722 | 0.9855 | 12 |
| Macro average | 0.9872 | 0.9861 | 0.9861 | 40 |
| Weighted average | 0.9846 | 0.9833 | 0.9833 | 40 |
| Accuracy |  |  | 0.9833 | 40 |

## 2D CNN + augmentation: window level

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Normal | 1.0000 | 0.9853 | 0.9925 | 409 |
| Inner race | 0.9297 | 0.9804 | 0.9541 | 1,410 |
| Ball | 0.9830 | 0.9549 | 0.9685 | 1,411 |
| Outer race | 0.9709 | 0.9483 | 0.9592 | 1,413 |
| Macro average | 0.9709 | 0.9672 | 0.9686 | 4,643 |
| Weighted average | 0.9646 | 0.9633 | 0.9634 | 4,643 |
| Accuracy |  |  | 0.9633 | 4,643 |

## ResNet-18 + augmentation: recording level

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Normal | 1.0000 | 1.0000 | 1.0000 | 4 |
| Inner race | 1.0000 | 0.9722 | 0.9855 | 12 |
| Ball | 1.0000 | 1.0000 | 1.0000 | 12 |
| Outer race | 0.9744 | 1.0000 | 0.9867 | 12 |
| Macro average | 0.9936 | 0.9931 | 0.9930 | 40 |
| Weighted average | 0.9923 | 0.9917 | 0.9917 | 40 |
| Accuracy |  |  | 0.9917 | 40 |

## ResNet-18 + augmentation: window level

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Normal | 1.0000 | 1.0000 | 1.0000 | 409 |
| Inner race | 0.9992 | 0.9565 | 0.9770 | 1,410 |
| Ball | 0.9877 | 0.9988 | 0.9932 | 1,411 |
| Outer race | 0.9715 | 1.0000 | 0.9851 | 1,413 |
| Macro average | 0.9896 | 0.9888 | 0.9888 | 4,643 |
| Weighted average | 0.9874 | 0.9864 | 0.9864 | 4,643 |
| Accuracy |  |  | 0.9864 | 4,643 |
