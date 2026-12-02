import timm
from torch import nn
from dataset import load_classes


def create_scratch_model(num_classes: int | None = None) -> nn.Module:
    """Create a grayscale ResNet-18 with randomly initialized, trainable weights."""
    return timm.create_model(
        "resnet18",
        pretrained=False,
        num_classes=len(load_classes()) if num_classes is None else num_classes,
        in_chans=1,
    )
