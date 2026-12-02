import argparse
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from model import create_scratch_model
from dataset import load_classes


ROOT = Path(__file__).resolve().parent
SEED = 42


def main() -> None:
    parser = argparse.ArgumentParser(description="Save random scratch weights and a separate pretrained reference.")
    parser.add_argument("--skip-reference", action="store_true", help="Keep the existing pretrained reference without downloading it again.")
    parser.add_argument("--classes", type=Path, help="Ordered category JSON; defaults to the active classes.json.")
    args = parser.parse_args()
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    classes = load_classes(args.classes)
    if len(classes) < 5 or len(classes) != len(set(classes)):
        parser.error("Choose at least five distinct categories.")
    suffix = "" if len(classes) == 10 else f"_{len(classes)}"
    checkpoint_path = artifacts / f"resnet18_scratch_initial{suffix}.pt"
    metadata_path = artifacts / f"initialization{suffix}.json"

    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["num_classes"] != len(classes):
            raise ValueError("Existing initialization has a different output count. Preserve it and initialize a new checkpoint for the new categories.")
        if checkpoint["class_names"] is None and checkpoint["training_steps"] == 0:
            checkpoint["class_names"] = classes
            torch.save(checkpoint, checkpoint_path)
            metadata = {key: value for key, value in checkpoint.items() if key != "model_state_dict"}
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
            print("Attached category labels to the existing random weights.", flush=True)
        elif checkpoint["class_names"] != classes:
            raise ValueError("Category order differs from the saved initialization. Preserve that checkpoint and create a new one.")
        print(f"Keeping existing initialization: {checkpoint_path}", flush=True)
    else:
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        model = create_scratch_model(len(classes))
        metadata = {
            "architecture": "resnet18",
            "pretrained": False,
            "seed": SEED,
            "num_classes": len(classes),
            "in_chans": 1,
            "input_size": [1, 224, 224],
            "class_names": classes,
            "training_steps": 0,
            "python_version": platform.python_version(),
            "package_versions": {
                package: version(package) for package in ("torch", "torchvision", "timm")
            },
        }
        torch.save({**metadata, "model_state_dict": model.state_dict()}, checkpoint_path)
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Saved random initialization: {checkpoint_path}", flush=True)

    # The ImageNet reference is stored separately and never loaded into the scratch model.
    if args.skip_reference:
        print("Kept the existing pretrained reference. No training has been performed.", flush=True)
        return
    reference = ROOT / "models" / "resnet18-imagenet"
    source = json.loads((reference / "source.json").read_text())
    hf_hub_download(
        repo_id=source["repository"],
        revision=source["revision"],
        filename="model.safetensors",
        local_dir=reference,
        token=False,
    )
    print(f"Saved pretrained comparison reference: {reference}", flush=True)
    print(f"Apple GPU (MPS) available: {torch.backends.mps.is_available()}", flush=True)
    print("Initialization complete. No training has been performed.", flush=True)


if __name__ == "__main__":
    main()
