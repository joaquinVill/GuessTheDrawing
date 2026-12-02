"""Score completed ablation checkpoints on the original 50,000 test drawings."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ablation_train import BRAIN, ROOT, checksum, write_json
from dataset import QuickDrawDataset, get_device
from transfer_model import TransferModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, action="append")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    device = get_device() if args.device == "auto" else torch.device(args.device)
    setup_start = time.monotonic()
    backbone = None
    heads = {}
    for run in args.run_dir:
        config = json.loads((run / "config.json").read_text())
        summary = json.loads((run / "summary.json").read_text())
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        if (summary["status"] != "completed" or checkpoint["config"] != config
                or checkpoint["best_epoch"] != summary["best_epoch"]):
            raise ValueError(f"Invalid selected checkpoint in {run}")
        if (run / "test-metrics.json").exists() or run in heads:
            raise ValueError(f"Duplicate evaluation output for {run}")
        identity = tuple(config[key] for key in (
            "dataset_version", "manifest_sha256", "class_names", "subset_manifest_sha256", "batch_size"
        ))
        state = checkpoint["model_state_dict"]
        backbone_state = {key.removeprefix("backbone."): value for key, value in state.items()
                          if key.startswith("backbone.")}
        if backbone is None:
            model = TransferModel(len(config["class_names"]), load_pretrained=False)
            model.backbone.load_state_dict(backbone_state)
            backbone = model.backbone
            reference_state = backbone_state
            reference_identity = identity
        elif (identity != reference_identity or backbone_state.keys() != reference_state.keys()
              or any(not torch.equal(reference_state[k], v) for k, v in backbone_state.items())):
            raise ValueError(f"Backbone or evaluation protocol differs in {run}")
        head = nn.Linear(backbone.num_features, len(config["class_names"]))
        head.load_state_dict({"weight": state["classifier.weight"], "bias": state["classifier.bias"]})
        heads[run] = head.to(device).eval()

    version, manifest_sha, classes, subset_sha, batch_size = reference_identity
    data = BRAIN / "data" / version
    manifest = json.loads((data / "manifest.json").read_text())
    if checksum(data / "manifest.json") != manifest_sha or manifest["classes"] != classes:
        raise ValueError("Dataset identity or class order changed.")
    if checksum(ROOT / "subset-manifest.json") != subset_sha:
        raise ValueError("Fixed subset manifest changed.")
    for name, expected in manifest["splits"]["test"]["file_sha256"].items():
        if checksum(data / "test" / name) != expected:
            raise ValueError(f"Held-out file changed: {name}")

    backbone.to(device).eval()
    loader = DataLoader(QuickDrawDataset("test", version=version, mode="transfer"),
                        batch_size=batch_size, shuffle=False, num_workers=0)
    totals = {run: torch.zeros(3, device=device) for run in heads}
    count = 0
    start = time.monotonic()
    with torch.inference_mode():
        for step, (images, labels) in enumerate(loader, start=1):
            features = backbone(images.to(device))
            labels = labels.to(device)
            for run, head in heads.items():
                # Feature dropout is the identity in evaluation mode in every condition.
                logits = head(features)
                predictions = logits.topk(5, dim=1).indices
                totals[run] += torch.stack((
                    (predictions[:, 0] == labels).sum(),
                    (predictions == labels[:, None]).any(dim=1).sum(),
                    nn.functional.cross_entropy(logits, labels, reduction="sum"),
                ))
            count += len(labels)
            if step % 250 == 0 or count == len(loader.dataset):
                print(f"Scored {count:,}/{len(loader.dataset):,} drawings for {len(heads)} heads", flush=True)

    if count != manifest["splits"]["test"]["count"] or count != 50000:
        raise ValueError(f"Unexpected held-out sample count: {count}")
    scores = {run: total.cpu().tolist() for run, total in totals.items()}
    elapsed = time.monotonic() - start
    for run, (correct, top5, loss) in scores.items():
        if not torch.isfinite(torch.tensor(loss)):
            raise ValueError(f"Non-finite held-out loss for {run}")
        write_json({
            "split": "test", "samples": count, "top1_accuracy": correct / count,
            "top5_accuracy": top5 / count, "cross_entropy": loss / count,
            "checkpoint_sha256": checksum(run / "best.pt"), "dataset_manifest_sha256": manifest_sha,
            "device": str(device), "shared_evaluation_seconds": elapsed,
            "evaluation_setup_seconds": start - setup_start, "shared_head_count": len(heads),
        }, run / "test-metrics.json")
        print(f"{run.name}: test top-1 {100 * correct / count:.3f}%", flush=True)


if __name__ == "__main__":
    main()
