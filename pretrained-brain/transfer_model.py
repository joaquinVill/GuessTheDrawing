from pathlib import Path

import timm
import torch
from safetensors.torch import load_file
from torch import nn


REFERENCE = Path(__file__).resolve().parents[1] / "brain/models/resnet18-imagenet"


class TransferModel(nn.Module):
    """Frozen ImageNet ResNet-18 features followed by a trainable classifier."""

    def __init__(self, num_classes: int, load_pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = timm.create_model("resnet18", pretrained=False, in_chans=3)
        if load_pretrained:
            self.backbone.load_state_dict(load_file(REFERENCE / "model.safetensors", device="cpu"))
        self.backbone.reset_classifier(0)
        self.backbone.requires_grad_(False)
        self.classifier = nn.Linear(self.backbone.num_features, num_classes)
        self.backbone.eval()

    def train(self, mode: bool = True):
        # The shared epoch loop calls model.train(); keep backbone buffers frozen too.
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: [batch, 3, 224, 224]; features: [batch, 512]; logits: [batch, classes].
        with torch.no_grad():
            features = self.backbone(images)
        return self.classifier(features)
