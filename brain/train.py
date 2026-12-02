import argparse
import fcntl
import hashlib
import json
import logging
import math
import os
import platform
import random
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import DEFAULT_VERSION, ROOT, create_dataloaders, get_device, seed_everything
from model import create_scratch_model


class TimeLimitReached(Exception):
    pass


def atomic_checkpoint(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as output:
        torch.save(payload, output)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def write_json(payload: dict | list, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as output:
        json.dump(payload, output, indent=2, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def checksum(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    deadline: float,
    smoke: bool,
) -> dict:
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    batches = min(2, len(loader)) if smoke else len(loader)
    with torch.set_grad_enabled(training):
        for step, (images, labels) in enumerate(loader, start=1):
            if time.monotonic() >= deadline:
                raise TimeLimitReached
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)  # [batch, classes] logits; cross-entropy applies softmax internally.
            loss = nn.functional.cross_entropy(logits, labels)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError("Non-finite loss; stopping before another optimizer update.")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True, foreach=False)
                optimizer.step()
            count += labels.size(0)
            total_loss += loss_value * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            if step % 250 == 0 or step == batches:
                logging.info("%s batch %d/%d | loss %.4f | accuracy %.2f%%",
                             "Train" if training else "Validation", step, batches,
                             total_loss / count, 100 * correct / count)
            if step == batches:
                break
    return {"loss": total_loss / count, "accuracy": correct / count, "samples": count, "steps": batches}


def snapshot(model, optimizer, scheduler, loaders, config, history, best_loss, best_epoch, bad_epochs, elapsed, device) -> dict:
    # Build CPU copies without moving the live model/optimizer off the GPU.
    optimizer_state = optimizer.state_dict()
    optimizer_state["state"] = {
        parameter: {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                    for key, value in state.items()}
        for parameter, state in optimizer_state["state"].items()
    }
    numpy_state = np.random.get_state()
    return {
        "architecture": "resnet18", "pretrained": False,
        "seed": config["seed"],
        "num_classes": len(config["class_names"]), "in_chans": 1, "input_size": [1, 224, 224],
        "class_names": config["class_names"], "preprocessing": config["preprocessing"],
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "optimizer_state_dict": optimizer_state, "scheduler_state_dict": scheduler.state_dict(),
        "epoch": len(history), "training_steps": sum(row["train"]["steps"] for row in history),
        "history": history, "best_validation_loss": best_loss, "best_epoch": best_epoch,
        "bad_epochs": bad_epochs, "elapsed_seconds": elapsed, "config": config,
        "torch_rng_state": torch.get_rng_state(), "python_rng_state": random.getstate(),
        "numpy_rng_state": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        "loader_rng_states": {split: loader.generator.get_state() for split, loader in loaders.items()},
        "mps_rng_state": torch.mps.get_rng_state().cpu() if device.type == "mps" else None,
        "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
    }


def restore_random_states(checkpoint: dict, loaders: dict, device: torch.device) -> None:
    torch.set_rng_state(checkpoint["torch_rng_state"])
    random.setstate(checkpoint["python_rng_state"])
    numpy_state = checkpoint["numpy_rng_state"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    for split, state in checkpoint["loader_rng_states"].items():
        loaders[split].generator.set_state(state)
    if device.type == "mps" and checkpoint["mps_rng_state"] is not None:
        torch.mps.set_rng_state(checkpoint["mps_rng_state"])
    if device.type == "cuda" and checkpoint["cuda_rng_states"] is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])


def train(args, directory: Path) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(directory / "training.log"),
    ])
    seed_everything(args.seed)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    loaders = create_dataloaders(batch_size=args.batch_size, version=args.dataset_version,
                                seed=args.seed, splits=("train", "validation"))
    manifest = loaders["train"].dataset.manifest
    data_directory = ROOT / "data" / args.dataset_version
    for split in loaders:
        for name, expected in manifest["splits"][split]["file_sha256"].items():
            if checksum(data_directory / split / name) != expected:
                raise ValueError(f"Prepared data checksum mismatch: {split}/{name}")
    config = {
        key: getattr(args, key) for key in
        ("batch_size", "learning_rate", "weight_decay", "seed", "dataset_version", "smoke")
    }
    config.update({
        "class_names": manifest["classes"], "preprocessing": manifest["preprocessing"],
        "dataset_manifest_sha256": checksum(data_directory / "manifest.json"),
        "device": str(device), "platform": platform.platform(), "python": platform.python_version(),
        "epoch_limit": args.epochs, "patience": args.patience, "max_hours": args.max_hours,
        "packages": {package: version(package) for package in ("torch", "torchvision", "timm", "numpy")},
    })
    model = create_scratch_model(len(manifest["classes"]))
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(directory / "latest.pt", map_location="cpu", weights_only=True)
        for key in ("batch_size", "learning_rate", "weight_decay", "seed", "dataset_version", "smoke",
                    "class_names", "dataset_manifest_sha256", "preprocessing"):
            if config[key] != checkpoint["config"][key]:
                raise ValueError(f"Resume setting differs: {key}. Use the original run's setting.")
        config["initialization_sha256"] = checkpoint["config"].get("initialization_sha256")
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        suffix = "" if len(manifest["classes"]) == 10 else f"_{len(manifest['classes'])}"
        initial_path = ROOT / "artifacts" / f"resnet18_scratch_initial{suffix}.pt"
        initial = torch.load(initial_path, map_location="cpu", weights_only=True)
        if initial["pretrained"] or initial["training_steps"] != 0:
            raise ValueError("Scratch initialization must be untrained and contain no pretrained weights.")
        if initial["class_names"] != manifest["classes"]:
            raise ValueError("Initialization labels differ from the prepared dataset.")
        if args.seed == initial["seed"]:
            model.load_state_dict(initial["model_state_dict"])
            config["initialization_sha256"] = checksum(initial_path)
        else:
            # create_scratch_model used this run's seed; all its weights are newly random.
            config["initialization_sha256"] = None
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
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
        # latest.pt is authoritative: an interrupted epoch's partial updates are discarded.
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
    parser = argparse.ArgumentParser(description="Train scratch ResNet-18 using training/validation data only.")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--run-dir", type=Path, help="New output directory; must not already exist.")
    output.add_argument("--resume", type=Path, help="Existing run directory containing latest.pt.")
    parser.add_argument("--epochs", type=int, default=30, help="Total epoch ceiling, including completed resumed epochs.")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-hours", type=float, default=7.0, help="Wall-clock budget for this invocation.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-version", default=DEFAULT_VERSION)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--smoke", action="store_true", help="Only two train/validation batches per epoch; not a real experiment.")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.seed < 0:
        parser.error("Epochs, patience, and batch size must be positive; seed must be nonnegative.")
    if not all(math.isfinite(value) for value in (args.max_hours, args.learning_rate, args.weight_decay)):
        parser.error("Numeric settings must be finite.")
    if args.max_hours <= 0 or args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("Time budget and learning rate must be positive; weight decay cannot be negative.")
    directory = args.resume or args.run_dir or ROOT / "artifacts/runs" / datetime.now(timezone.utc).strftime("scratch-%Y%m%dT%H%M%S%fZ")
    directory = directory.resolve()
    if args.resume:
        if not (directory / "latest.pt").is_file():
            parser.error("Resume directory must contain latest.pt.")
    else:
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("Run directory already exists. Use --resume or choose a new --run-dir.")
    # macOS/Linux advisory lock releases automatically, including after a process crash.
    with (directory / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another process is already training in this run directory.")
        train(args, directory)


if __name__ == "__main__":
    main()
