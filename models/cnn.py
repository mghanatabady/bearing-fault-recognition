"""CNN architectures for the paired CWRU input modalities."""

from torch import nn


class WaveformCNN(nn.Module):
    """Map (N, 1, 2048) waveforms to four class logits."""

    def __init__(self, dropout=0.3):
        super().__init__()
        layers = []
        for incoming, outgoing, kernel in [(1, 32, 9), (32, 64, 5), (64, 128, 3)]:
            layers.extend([
                nn.Conv1d(incoming, outgoing, kernel, padding=kernel // 2, bias=False),
                nn.BatchNorm1d(outgoing), nn.ReLU(), nn.MaxPool1d(4),
            ])
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, 4))

    def forward(self, waveform):
        return self.classifier(self.features(waveform))


class SpectrogramCNN(nn.Module):
    """Map (N, 1, 129, 15) log spectrograms to four class logits."""

    def __init__(self, dropout=0.3):
        super().__init__()
        layers = []
        for incoming, outgoing, pool in [(1, 32, (2, 2)), (32, 64, (2, 2)), (64, 128, (2, 1))]:
            layers.extend([
                nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
                nn.BatchNorm2d(outgoing), nn.ReLU(), nn.MaxPool2d(pool),
            ])
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, 4))

    def forward(self, spectrogram):
        return self.classifier(self.features(spectrogram))
