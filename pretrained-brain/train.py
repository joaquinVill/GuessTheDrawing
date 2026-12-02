import argparse
import fcntl
import json
import logging
import math
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch

from transfer_model import REFERENCE, TransferModel


ROOT = Path(__file__).resolve().parent
BRAIN = ROOT.parent / "brain"
# Reuse the original modules; the transfer model has a distinct name to avoid collisions.
sys.path.insert(0, str(BRAIN))
from dataset import DEFAULT_VERSION, create_dataloaders, get_device, seed_everything
from train import (
    TimeLimitReached, atomic_checkpoint, checksum, restore_random_states,
    run_epoch, snapshot as scratch_snapshot, write_json,
)


def snapshot(*args) -> dict:
    payload = scratch_snapshot(*args)
    payload.update({
        "pretrained": True, "training_mode": "frozen_features",
        "in_chans": 3, "input_size": [3, 224, 224],
        "pretrained_source": payload["config"]["pretrained_source"],
    })
    return payload


def prepare(args):
    seed_everything(args.seed)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    loaders = create_dataloaders(batch_size=args.batch_size, version=args.dataset_version,
                                mode="transfer", seed=args.seed, splits=("train", "validation"))
    manifest = loaders["train"].dataset.manifest
    directory = BRAIN / "data" / args.dataset_version
    for split in loaders:
        for name, expected in manifest["splits"][split]["file_sha256"].items():
            if checksum(directory / split / name) != expected:
                raise ValueError(f"Prepared data checksum mismatch: {split}/{name}")
    reference_config = json.loads((REFERENCE / "config.json").read_text())
    preprocessing = manifest["preprocessing"]["transfer"]
    for key in ("mean", "std"):
        if preprocessing[key] != reference_config["pretrained_cfg"][key]:
            raise ValueError(f"Transfer preprocessing differs from pretrained reference: {key}")
    if preprocessing["channels"] != 3 or manifest["preprocessing"]["input_size"] != [224, 224]:
        raise ValueError("Transfer model expects three-channel 224 x 224 inputs.")
    config = {
        key: getattr(args, key) for key in
        ("batch_size", "learning_rate", "weight_decay", "seed", "dataset_version", "smoke")
    }
    config.update({
        "training_mode": "frozen_features",
        "class_names": manifest["classes"], "preprocessing": manifest["preprocessing"],
        "dataset_manifest_sha256": checksum(directory / "manifest.json"),
        "pretrained_source": {
            **json.loads((REFERENCE / "source.json").read_text()),
            "weights_sha256": checksum(REFERENCE / "model.safetensors"),
            "config_sha256": checksum(REFERENCE / "config.json"),
        },
        "device": str(device), "platform": platform.platform(), "python": platform.python_version(),
        "epoch_limit": args.epochs, "patience": args.patience, "max_hours": args.max_hours,
        "packages": {package: version(package) for package in ("torch", "torchvision", "timm", "numpy", "safetensors")},
    })
    model = TransferModel(len(manifest["classes"]), load_pretrained=not bool(args.resume)).to(device)
    config["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config["total_parameters"] = sum(p.numel() for p in model.parameters())
    return model, loaders, config, device


def check_setup(args) -> None:
    """Read-only preparation check: no optimizer, training, or run artifacts."""
    model, loaders, config, device = prepare(args)
    model.train()
    assert not any(module.training for module in model.backbone.modules())
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    assert all(parameter.requires_grad for parameter in model.classifier.parameters())
    buffers = {key: value.detach().clone() for key, value in model.backbone.named_buffers()}
    images, labels = next(iter(loaders["train"]))
    with torch.no_grad():
        logits = model(images[:2].to(device))
    assert logits.shape == (min(2, len(labels)), len(config["class_names"]))
    assert torch.isfinite(logits).all()
    assert all(torch.equal(value, buffers[key]) for key, value in model.backbone.named_buffers())
    print(f"Ready: {len(config['class_names'])} categories; device {device}; "
          f"{config['trainable_parameters']:,} trainable classifier parameters.")
    print(f"Train: {len(loaders['train'].dataset):,}; validation: {len(loaders['validation'].dataset):,}.")
    print("Local weights, data checksums, normalization, frozen buffers, and output shape verified.")
    print("No optimizer steps performed, no run created, and no test data opened.")


def train(args, directory: Path) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(directory / "training.log"),
    ])
    model, loaders, config, device = prepare(args)
    manifest = loaders["train"].dataset.manifest
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(directory / "latest.pt", map_location="cpu", weights_only=True)
        for key in ("training_mode", "batch_size", "learning_rate", "weight_decay", "seed",
                    "dataset_version", "smoke", "class_names", "dataset_manifest_sha256",
                    "preprocessing", "pretrained_source"):
            if config[key] != checkpoint["config"].get(key):
                raise ValueError(f"Resume setting differs: {key}. Use the original run's setting.")
        model.load_state_dict(checkpoint["model_state_dict"])
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)
    history = checkpoint["history"] if checkpoint else []
    best_loss = checkpoint["best_validation_loss"] if checkpoint else None
    best_epoch = checkpoint["best_epoch"] if checkpoint else None
    bad_epochs = checkpoint["bad_epochs"] if checkpoint else 0
    previous_elapsed = checkpoint["elapsed_seconds"] if checkpoint else 0.0
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        restore_random_states(checkpoint, loaders, device)
    write_json(config, directory / ("resume_config.json" if args.resume else "config.json"))
    write_json(manifest, directory / "dataset_manifest.json")
    write_json(history, directory / "history.json")
    logging.info("Run: %s | device %s | batch %d | seed %d%s", directory, device, args.batch_size,
                 args.seed, " | SMOKE RUN: two batches per split" if args.smoke else "")
    logging.info("Frozen backbone; %s trainable classifier parameters.", config["trainable_parameters"])
    logging.info("Starting after epoch %d; maximum %d epochs, patience %d, time budget %.1f hours.",
                 len(history), args.epochs, args.patience, args.max_hours)
    start = time.monotonic()
    deadline = start + args.max_hours * 3600
    if not checkpoint:
        atomic_checkpoint(snapshot(model, optimizer, scheduler, loaders, config, history, best_loss,
                                   best_epoch, bad_epochs, 0.0, device), directory / "latest.pt")
    status = "completed"
    try:
        if bad_epochs >= args.patience:
            status = "early_stopped"
        else:
            for epoch in range(len(history) + 1, args.epochs + 1):
                epoch_start = time.monotonic()
                learning_rate = optimizer.param_groups[0]["lr"]
                logging.info("Epoch %d/%d | learning rate %.6g", epoch, args.epochs, learning_rate)
                training = run_epoch(model, loaders["train"], device, optimizer, deadline, args.smoke)
                validation = run_epoch(model, loaders["validation"], device, None, deadline, args.smoke)
                improved = best_loss is None or validation["loss"] < best_loss
                if improved:
                    best_loss, best_epoch, bad_epochs = validation["loss"], epoch, 0
                else:
                    bad_epochs += 1
                scheduler.step(validation["loss"])
                history.append({"epoch": epoch, "train": training, "validation": validation,
                                "learning_rate": learning_rate, "seconds": time.monotonic() - epoch_start})
                payload = snapshot(model, optimizer, scheduler, loaders, config, history, best_loss,
                                   best_epoch, bad_epochs, previous_elapsed + time.monotonic() - start, device)
                if improved:
                    atomic_checkpoint(payload, directory / "best.pt")
                atomic_checkpoint(payload, directory / "latest.pt")
                write_json(history, directory / "history.json")
                logging.info("Epoch %d saved | validation loss %.4f | accuracy %.2f%% | best epoch %s | %.1f min",
                             epoch, validation["loss"], 100 * validation["accuracy"], best_epoch,
                             history[-1]["seconds"] / 60)
                if bad_epochs >= args.patience:
                    status = "early_stopped"
                    break
    except (KeyboardInterrupt, TimeLimitReached) as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "time_limit"
        logging.warning("Stopped: %s. Resume latest.pt to repeat any unfinished epoch.", status)
    except Exception:
        status = "failed"
        logging.exception("Training failed. Existing completed-epoch checkpoints are preserved.")
        raise
    finally:
        saved = torch.load(directory / "latest.pt", map_location="cpu", weights_only=True)
        write_json({
            "status": status, "completed_epochs": saved["epoch"], "best_epoch": saved["best_epoch"],
            "best_validation_loss": saved["best_validation_loss"],
            "elapsed_seconds_this_process": time.monotonic() - start,
            "elapsed_seconds_completed_epochs": saved["elapsed_seconds"],
            "smoke": args.smoke, "epoch_limit": args.epochs, "patience": args.patience,
            "max_hours_this_process": args.max_hours,
        }, directory / "summary.json")
        logging.info("Status: %s | completed epochs: %d | best epoch: %s", status, saved["epoch"], saved["best_epoch"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a classifier on frozen local ResNet-18 features.")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--run-dir", type=Path, help="New output directory; must not already exist.")
    output.add_argument("--resume", type=Path, help="Existing transfer run containing latest.pt.")
    parser.add_argument("--epochs", type=int, default=30, help="Total epoch ceiling, including completed resumed epochs.")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-hours", type=float, default=12.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-version", default=DEFAULT_VERSION)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--smoke", action="store_true", help="Two training/validation batches per epoch; does update the classifier.")
    parser.add_argument("--check", action="store_true", help="Verify preparation without training, creating a run, or reading test data.")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.seed < 0:
        parser.error("Epochs, patience, and batch size must be positive; seed must be nonnegative.")
    if not all(math.isfinite(value) for value in (args.max_hours, args.learning_rate, args.weight_decay)):
        parser.error("Numeric settings must be finite.")
    if args.max_hours <= 0 or args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("Time budget and learning rate must be positive; weight decay cannot be negative.")
    if Path(args.dataset_version).name != args.dataset_version or args.dataset_version in (".", ".."):
        parser.error("Use a dataset version name, not a path.")
    if args.check:
        if args.resume or args.run_dir or args.smoke:
            parser.error("Use --check without --resume, --run-dir, or --smoke.")
        check_setup(args)
        return
    directory = args.resume or args.run_dir or ROOT / "artifacts/runs" / datetime.now(timezone.utc).strftime("transfer-%Y%m%dT%H%M%S%fZ")
    directory = directory.resolve()
    if args.resume:
        if not (directory / "latest.pt").is_file():
            parser.error("Resume directory must contain latest.pt.")
    else:
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("Run directory already exists. Use --resume or choose a new --run-dir.")
    with (directory / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another process is already training in this run directory.")
        train(args, directory)


if __name__ == "__main__":
    main()
