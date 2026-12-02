"""Isolated, matched-budget frozen-feature ablation experiment."""

import argparse
import hashlib
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
BRAIN = ROOT.parent / "brain"
TRANSFER = ROOT.parent / "pretrained-brain"
sys.path.insert(0, str(TRANSFER))
from transfer_model import REFERENCE, TransferModel
sys.path.insert(0, str(BRAIN))
from dataset import QuickDrawDataset, get_device, seed_everything
from train import checksum, run_epoch, write_json

CONDITIONS = {"reference": (False, 0.0), "augmentation": (True, 0.0), "dropout": (False, 0.3)}


class AblationModel(TransferModel):
    def __init__(self, num_classes: int, dropout: float):
        super().__init__(num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, images):
        with torch.no_grad():
            features = self.backbone(images)
        return self.classifier(self.dropout(features))


def subset_indices(labels, per_class, class_count):
    counts = np.zeros(class_count, dtype=np.int64)
    indices = []
    for index, label in enumerate(labels):
        label = int(label)
        if counts[label] < per_class:
            indices.append(index)
            counts[label] += 1
        if np.all(counts == per_class):
            break
    if not np.all(counts == per_class):
        raise ValueError(f"Split lacks {per_class} examples in every class: {counts.tolist()}")
    return indices


def prepare(args):
    manifest_path = BRAIN / "data" / args.dataset_version / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    datasets = {}
    indices = {}
    for split, per_class in (("train", args.train_per_class), ("validation", args.validation_per_class)):
        for name, expected in manifest["splits"][split]["file_sha256"].items():
            if checksum(manifest_path.parent / split / name) != expected:
                raise ValueError(f"Prepared split checksum mismatch: {split}/{name}")
        dataset = QuickDrawDataset(split, version=args.dataset_version, mode="transfer")
        indices[split] = subset_indices(dataset.labels, per_class, len(manifest["classes"]))
        datasets[split] = dataset
    if args.condition == "augmentation":
        # Training only; validation preprocessing remains exactly the reference transform.
        datasets["train"].transform = transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.07, 0.07), scale=(0.92, 1.08)),
            datasets["train"].transform,
        ])
    fingerprint = hashlib.sha256(json.dumps(indices, separators=(",", ":")).encode()).hexdigest()
    return manifest, checksum(manifest_path), datasets, indices, fingerprint


def execute(args):
    seed_everything(args.seed)
    manifest, manifest_hash, datasets, indices, fingerprint = prepare(args)
    augmented, dropout = CONDITIONS[args.condition]
    subset_path = ROOT / "subset-manifest.json"
    subset = {
        "selection": "first N examples per class in immutable prepared split order",
        "dataset_version": args.dataset_version, "dataset_manifest_sha256": manifest_hash,
        "class_names": manifest["classes"], "indices": indices,
        "indices_sha256": fingerprint,
    }
    if args.prepare:
        if subset_path.exists():
            if json.loads(subset_path.read_text()) != subset:
                raise ValueError("Existing subset manifest differs; preserve the original protocol.")
        else:
            write_json(subset, subset_path)
        print(f"Prepared {subset_path}: {len(indices['train'])} train, {len(indices['validation'])} validation")
        return
    if not subset_path.is_file() or json.loads(subset_path.read_text()) != subset:
        raise ValueError("Run --prepare first; subset manifest must match this run exactly.")
    config = {
        "condition": args.condition, "augmentation": augmented, "dropout": dropout,
        "seed": args.seed, "dataset_version": args.dataset_version,
        "manifest_sha256": manifest_hash, "subset_indices_sha256": fingerprint,
        "subset_manifest_sha256": checksum(subset_path),
        "train_per_class": args.train_per_class,
        "validation_per_class": args.validation_per_class,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": 0.001, "weight_decay": 0.0001,
        "selection": "minimum validation cross-entropy", "class_names": manifest["classes"],
        "preprocessing": manifest["preprocessing"],
    }
    if args.check:
        print(json.dumps({"config": config, "split_sizes": {s: len(i) for s, i in indices.items()}}, indent=2))
        return
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(config, output / "config.json")
    device = get_device() if args.device == "auto" else torch.device(args.device)
    config.update({
        "device": str(device), "platform": platform.platform(), "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "torchvision", "timm", "numpy", "safetensors")},
        "backbone_sha256": checksum(REFERENCE / "model.safetensors"),
        "affine": {"degrees": 10, "translate": [0.07, 0.07], "scale": [0.92, 1.08]} if augmented else None,
    })
    write_json(config, output / "config.json")
    loaders = {
        split: DataLoader(Subset(datasets[split], indices[split]), batch_size=args.batch_size,
                          shuffle=split == "train", generator=torch.Generator().manual_seed(args.seed),
                          num_workers=0)
        for split in ("train", "validation")
    }
    model = AblationModel(len(manifest["classes"]), dropout).to(device)
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=0.001, weight_decay=0.0001)
    history = []
    best_loss = float("inf")
    best_epoch = None
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.monotonic()
        train = run_epoch(model, loaders["train"], device, optimizer, float("inf"), False)
        validation = run_epoch(model, loaders["validation"], device, None, float("inf"), False)
        history.append({"epoch": epoch, "train": train, "validation": validation,
                        "seconds": time.monotonic() - epoch_start})
        write_json(history, output / "history.json")
        if validation["loss"] < best_loss:
            best_loss, best_epoch = validation["loss"], epoch
            torch.save({"model_state_dict": model.state_dict(), "config": config,
                        "best_epoch": epoch, "validation": validation}, output / "best.pt")
        print(f"{args.condition} seed {args.seed} epoch {epoch}/{args.epochs}: "
              f"validation accuracy {validation['accuracy']:.4f}", flush=True)
    write_json({"status": "completed", "best_epoch": best_epoch,
                "best_validation_loss": best_loss,
                "best_validation_accuracy": history[best_epoch - 1]["validation"]["accuracy"],
                "elapsed_seconds": time.monotonic() - start}, output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dataset-version", default="quickdraw-50-v1")
    parser.add_argument("--train-per-class", type=int, default=250)
    parser.add_argument("--validation-per-class", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--prepare", action="store_true", help="Save fixed subset indices without training.")
    args = parser.parse_args()
    if min(args.train_per_class, args.validation_per_class, args.epochs, args.batch_size) < 1 or args.seed < 0:
        parser.error("Counts, epochs, and batch size must be positive; seed must be nonnegative.")
    if args.check and args.prepare:
        parser.error("Use either --check or --prepare.")
    if not (args.check or args.prepare) and args.output_dir is None:
        parser.error("--output-dir is required for training.")
    execute(args)


if __name__ == "__main__":
    main()
