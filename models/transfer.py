"""Transfer learning model: ResNet-18 pretrained on ImageNet (He et al., 2016)."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

# ResNet-18 was pretrained on 224 x 224 colour images.
IMAGE_SIZE = 224


def to_image(spectrogram):
    """Resize (N, 1, 129, 15) spectrograms to 224 x 224 and copy them to three channels.

    The inputs are already standardized with the training mean and standard deviation. They are close to
    mean 0 and standard deviation 1, which is also the input range of the pretrained network.
    """
    # The resize has no trainable part. Skipping its gradient also avoids a non-deterministic CUDA operation.
    with torch.no_grad():
        image = F.interpolate(spectrogram, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        return image.expand(-1, 3, -1, -1)


class ResNet18Transfer(nn.Module):
    """Map (N, 1, 129, 15) log spectrograms to four class logits.

    All layers are fine-tuned. Only the last layer is new, because ImageNet has 1,000 classes and this
    project has four.
    """

    def __init__(self, dropout=0.3, pretrained=True):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.backbone.fc.in_features, 4))

    def forward(self, spectrogram):
        return self.backbone(to_image(spectrogram))
