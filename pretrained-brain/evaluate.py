import argparse
import csv
import fcntl
import json
import math
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from transfer_model import TransferModel


ROOT = Path(__file__).resolve().parent
BRAIN = ROOT.parent / "brain"
sys.path.insert(0, str(BRAIN))
from dataset import DEFAULT_VERSION, create_dataloaders, get_device
from model import create_scratch_model
from train import checksum, write_json


def load_run(directory: Path, mode: str, manifest: dict, manifest_hash: str, smoke: bool):
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    summary = json.loads((directory / "summary.json").read_text())
    history = json.loads((directory / "history.json").read_text())
    if checkpoint["training_steps"] <= 0 or (checkpoint["config"]["smoke"] and not smoke):
        raise ValueError(f"Choose a trained, non-smoke checkpoint for final evaluation: {directory}")
    if checkpoint["architecture"] != "resnet18":
        raise ValueError("This comparison expects the two ResNet-18 baselines.")
    if checkpoint["config"]["dataset_manifest_sha256"] != manifest_hash:
        raise ValueError(f"Dataset identity differs from checkpoint: {directory}")
    if checkpoint["class_names"] != manifest["classes"] or checkpoint["num_classes"] != len(manifest["classes"]):
        raise ValueError(f"Class mapping differs from dataset: {directory}")
    if checkpoint["preprocessing"] != manifest["preprocessing"]:
        raise ValueError(f"Preprocessing differs from dataset: {directory}")
    channels = 1 if mode == "scratch" else 3
    if checkpoint["in_chans"] != channels or checkpoint["input_size"] != [channels, 224, 224]:
        raise ValueError(f"Unexpected checkpoint input shape: {directory}")
    if checkpoint["epoch"] != checkpoint["best_epoch"] or summary["best_epoch"] != checkpoint["epoch"]:
        raise ValueError(f"Checkpoint is not this run's selected best model: {directory}")
    if len(history) != summary["completed_epochs"] or summary["status"] not in (
        "completed", "early_stopped", "time_limit", "interrupted"
    ):
        raise ValueError(f"Run history/summary is incomplete or failed: {directory}")
    elapsed = summary["elapsed_seconds_completed_epochs"]
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError(f"Run is missing valid total training time: {directory}")
    if mode == "scratch":
        if checkpoint["pretrained"]:
            raise ValueError("Scratch baseline must have been trained from random initialization.")
        model = create_scratch_model(checkpoint["num_classes"])
    else:
        if not checkpoint["pretrained"] or checkpoint.get("training_mode") != "frozen_features":
            raise ValueError("Transfer baseline must use frozen pretrained features.")
        # The checkpoint contains all weights; evaluation needs no source model or network.
        model = TransferModel(checkpoint["num_classes"], load_pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    info = {
        "checkpoint": str(directory / "best.pt"), "checkpoint_sha256": checksum(directory / "best.pt"),
        "selected_epoch": checkpoint["epoch"], "completed_epochs": summary["completed_epochs"],
        "training_seconds": elapsed, "training_status": summary["status"],
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "selected_validation": checkpoint["history"][-1]["validation"],
        "training_config": checkpoint["config"],
    }
    return model, info


@torch.inference_mode()
def evaluate_model(model, loader, device, smoke: bool):
    model.to(device).eval()
    samples = min(len(loader.dataset), 2 * loader.batch_size) if smoke else len(loader.dataset)
    logits_output = np.empty((samples, len(loader.dataset.classes)), dtype=np.float32)
    labels_output = np.empty(samples, dtype=np.int64)
    loss_sum = correct = top5_correct = count = 0
    start = time.perf_counter()
    for step, (images, labels) in enumerate(loader, start=1):
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite evaluation logits.")
        loss_sum += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        indices = logits.topk(5, dim=1).indices
        correct += (indices[:, 0] == labels).sum().item()
        top5_correct += (indices == labels[:, None]).any(dim=1).sum().item()
        stop = count + len(labels)
        logits_output[count:stop] = logits.cpu().numpy()
        labels_output[count:stop] = labels.cpu().numpy()
        count = stop
        if step % 250 == 0 or count == samples:
            print(f"  {count:,}/{samples:,} drawings | accuracy {100 * correct / count:.2f}%", flush=True)
        if count == samples:
            break
    assert count == samples
    return {
        "samples": count, "top1_accuracy": correct / count, "top5_accuracy": top5_correct / count,
        "cross_entropy": loss_sum / count, "evaluation_seconds": time.perf_counter() - start,
    }, logits_output, labels_output


def compare(args) -> None:
    device = get_device() if args.device == "auto" else torch.device(args.device)
    split = "validation" if args.smoke else "test"
    directory = BRAIN / "data" / args.dataset_version
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest_hash = checksum(directory / "manifest.json")
    for name, expected in manifest["splits"][split]["file_sha256"].items():
        if checksum(directory / split / name) != expected:
            raise ValueError(f"Prepared data checksum mismatch: {split}/{name}")
    results = {}
    output = args.output_dir.resolve()
    with ExitStack() as stack:
        # Refuse to evaluate a run while its trainer is modifying checkpoints.
        models = {}
        for mode, run in (("scratch", args.scratch_run.resolve()), ("transfer", args.transfer_run.resolve())):
            if not (run / "best.pt").is_file():
                raise FileNotFoundError(f"Trained best.pt not found in {run}. Finish training first.")
            lock = stack.enter_context((run / "run.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            models[mode], results[mode] = load_run(run, mode, manifest, manifest_hash, args.smoke)
        output.mkdir(parents=True, exist_ok=False)
        expected_labels = None
        for mode, model in models.items():
            print(f"Evaluating {mode} on {split}, device {device}.", flush=True)
            loader = create_dataloaders(batch_size=args.batch_size, version=args.dataset_version,
                                        mode=mode, splits=(split,))[split]
            metrics, logits, labels = evaluate_model(model, loader, device, args.smoke)
            results[mode].update(metrics)
            np.save(output / f"{mode}_logits.npy", logits, allow_pickle=False)
            if expected_labels is None:
                expected_labels = labels
                np.save(output / "labels.npy", labels, allow_pickle=False)
            elif not np.array_equal(expected_labels, labels):
                raise ValueError("Evaluation drawing order differs between models.")
            model.to("cpu")
        scratch, transfer = results["scratch"], results["transfer"]
        report = {
            "smoke": args.smoke, "split": split, "device": str(device),
            "dataset_version": args.dataset_version, "dataset_manifest_sha256": manifest_hash,
            "class_names": manifest["classes"], "models": results,
            "accuracy_gap_percentage_points": 100 * (transfer["top1_accuracy"] - scratch["top1_accuracy"]),
            "top5_gap_percentage_points": 100 * (transfer["top5_accuracy"] - scratch["top5_accuracy"]),
            "training_time_gap_seconds": transfer["training_seconds"] - scratch["training_seconds"],
            "scratch_over_transfer_training_time": scratch["training_seconds"] / transfer["training_seconds"],
        }
        write_json(report, output / "comparison.json")
        fields = ("model", "top1_accuracy", "top5_accuracy", "cross_entropy", "training_seconds",
                  "completed_epochs", "selected_epoch", "trainable_parameters", "total_parameters")
        with (output / "comparison.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for mode, info in results.items():
                writer.writerow({"model": mode, **{key: info[key] for key in fields if key != "model"}})
    print(f"Saved {'SMOKE CHECK ONLY' if args.smoke else 'test comparison'} to {output}")
    print(f"Accuracy gap (transfer - scratch): {report['accuracy_gap_percentage_points']:+.2f} percentage points")
    print(f"Training-time gap (transfer - scratch): {report['training_time_gap_seconds']:+.1f} seconds")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare scratch and frozen-feature ResNet-18 checkpoints.")
    parser.add_argument("--scratch-run", type=Path, default=BRAIN / "artifacts/runs/scratch-50")
    parser.add_argument("--transfer-run", type=Path, default=ROOT / "artifacts/runs/transfer-50")
    parser.add_argument("--dataset-version", default=DEFAULT_VERSION)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Two validation batches only; never opens the held-out test split.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if Path(args.dataset_version).name != args.dataset_version or args.dataset_version in (".", ".."):
        parser.error("Use a dataset version name, not a path.")
    prefix = "smoke" if args.smoke else "comparison"
    args.output_dir = args.output_dir or ROOT / "artifacts" / datetime.now(timezone.utc).strftime(f"{prefix}-%Y%m%dT%H%M%S%fZ")
    compare(args)


if __name__ == "__main__":
    main()
