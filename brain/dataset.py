import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


ROOT = Path(__file__).resolve().parent
DEFAULT_VERSION = "quickdraw-50-v1"


def load_classes(path: Path | None = None) -> list[str]:
    classes = json.loads((path or ROOT / "classes.json").read_text())
    if not isinstance(classes, list) or not all(isinstance(name, str) and name for name in classes):
        raise ValueError("Category file must contain a JSON list of nonempty category names.")
    return classes


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_transform(preprocessing: dict):
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.Grayscale(num_output_channels=preprocessing["channels"]),
        transforms.ToTensor(),
        transforms.Normalize(preprocessing["mean"], preprocessing["std"]),
    ])


class QuickDrawDataset(Dataset):
    """Read compact 28×28 bitmaps; resize only the requested sample for ResNet."""

    def __init__(
        self, split: str, version: str = DEFAULT_VERSION, mode: str = "scratch"
    ) -> None:
        if split not in ("train", "validation", "test"):
            raise ValueError("Split must be train, validation, or test.")
        if mode not in ("scratch", "transfer"):
            raise ValueError("Mode must be scratch or transfer.")
        directory = ROOT / "data" / version
        self.manifest = json.loads((directory / "manifest.json").read_text())
        self.classes = self.manifest["classes"]
        self.images = np.load(directory / split / "images.npy", mmap_mode="r", allow_pickle=False)
        self.labels = np.load(directory / split / "labels.npy", mmap_mode="r", allow_pickle=False)
        self.transform = create_transform(self.manifest["preprocessing"][mode])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        # Source pixels use black background and light ink. ToTensor scales to [0, 1].
        image = Image.fromarray(np.array(self.images[index], copy=True))
        # Scratch output: float32 [1, 224, 224]; transfer: [3, 224, 224].
        return self.transform(image), int(self.labels[index])


def create_dataloaders(
    batch_size: int = 32,
    version: str = DEFAULT_VERSION,
    mode: str = "scratch",
    seed: int = 42,
    splits: tuple[str, ...] = ("train", "validation", "test"),
) -> dict[str, DataLoader]:
    # Zero workers avoids macOS spawn overhead for these small memory-mapped samples.
    # Pinning is enabled only for CUDA, not Apple's shared-memory MPS backend.
    return {
        split: DataLoader(
            QuickDrawDataset(split, version=version, mode=mode),
            batch_size=batch_size,
            shuffle=split == "train",
            generator=torch.Generator().manual_seed(seed),
            num_workers=0,
            pin_memory=get_device().type == "cuda",
            drop_last=False,
        )
        for split in splits
    }
