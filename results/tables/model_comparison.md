# Model comparison

The main score is recording macro-F1, averaged over seeds and then over the four unseen loads.

| Model | Load 0hp | Load 1hp | Load 2hp | Load 3hp | Recording macro f1 | Sd over loads | Window macro f1 | Window accuracy | Parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1D CNN + augmentation | 0.9187 | 1.0000 | 1.0000 | 0.9089 | 0.9569 | 0.0499 | 0.9472 | 0.9539 | 36,068 |
| 2D CNN + augmentation | 0.9429 | 1.0000 | 1.0000 | 1.0000 | 0.9857 | 0.0286 | 0.9668 | 0.9625 | 93,412 |
| ResNet-18 + augmentation | 1.0000 | 1.0000 | 1.0000 | 0.9714 | 0.9929 | 0.0143 | 0.9886 | 0.9866 | 11,178,564 |
