import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dataset import DEFAULT_VERSION, ROOT, load_classes


BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap"
CATEGORY_URL = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
LICENSE_URL = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/LICENSE"
SPLIT_RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}


def download(url: str, destination: Path) -> None:
    if destination.exists():
        print(f"Using cached {destination.name}", flush=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {destination.name}", flush=True)
    with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
        total = 0
        next_message = 25 * 1024 * 1024
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            total += len(chunk)
            if total >= next_message:
                print(f"  {destination.name}: {total // (1024 * 1024)} MiB", flush=True)
                next_message += 25 * 1024 * 1024
    temporary.replace(destination)


def checksum(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_preview(images: np.ndarray, labels: np.ndarray, classes: list[str], path: Path) -> None:
    preview = Image.new("RGB", (620, 100 * len(classes)), "white")
    draw = ImageDraw.Draw(preview)
    font = ImageFont.load_default(size=16)
    for label, name in enumerate(classes):
        draw.text((10, label * 100 + 40), f"{label}: {name}", fill="black", font=font)
        for column, index in enumerate(np.flatnonzero(labels == label)[:5]):
            # Invert only the human preview; stored/training pixels keep original polarity.
            tile = Image.fromarray(255 - images[index]).resize((84, 84))
            preview.paste(tile, (150 + column * 92, label * 100 + 8))
    preview.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a versioned Quick, Draw! subset.")
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--classes", type=Path, help="Ordered category JSON; defaults to the active classes.json.")
    parser.add_argument("--manifest-copy", type=Path, help="Where to save a readable copy of the frozen manifest.")
    parser.add_argument("--samples-per-class", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if Path(args.version).name != args.version or args.version in (".", ".."):
        parser.error("Use a simple dataset version name, not a path.")
    if args.samples_per_class < 10 or args.samples_per_class % 10:
        parser.error("Samples per class must be a positive multiple of ten.")
    if args.seed < 0:
        parser.error("Seed must be nonnegative.")
    classes = load_classes(args.classes)
    if len(classes) < 5 or len(classes) != len(set(classes)):
        parser.error("Choose at least five distinct categories in the category file.")

    directory = ROOT / "data" / args.version
    settings = {"classes": classes, "seed": args.seed, "samples_per_class": args.samples_per_class}
    manifest_path = directory / "manifest.json"
    # An alternate category list must not replace the active demo's manifest.
    copy_path = args.manifest_copy or ROOT / (
        "dataset_manifest.json" if args.classes is None else f"dataset_manifest_{args.version}.json"
    )
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if any(manifest[key] != value for key, value in settings.items()):
            parser.error("This dataset version is frozen. Choose a new --version for changed settings.")
        copy_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Dataset already prepared: {directory}. Existing splits preserved.")
        return

    raw = ROOT / "data" / "raw_numpy"
    download(CATEGORY_URL, raw / "categories.txt")
    download(LICENSE_URL, raw / "LICENSE.txt")
    available = set((raw / "categories.txt").read_text().splitlines())
    if not set(classes) <= available:
        parser.error(f"Unknown Quick, Draw! categories: {set(classes) - available}")

    buckets = {split: {key: [] for key in ("images", "labels", "source_indices", "image_hashes")} for split in SPLIT_RATIOS}
    seen: set[bytes] = set()
    sources = {}
    for label, category in enumerate(classes):
        url = f"{BASE_URL}/{quote(category)}.npy"
        path = raw / f"{category}.npy"
        download(url, path)
        images = np.load(path, mmap_mode="r", allow_pickle=False)
        if images.ndim != 2 or images.shape[1] != 784 or images.dtype != np.uint8:
            raise ValueError(f"Unexpected bitmap format in {path}")
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, label]))
        selected, hashes = [], []
        blanks = duplicates = 0
        for index in rng.permutation(len(images)):
            row = images[index]
            if not np.any(row):
                blanks += 1
                continue
            digest = hashlib.sha256(row.tobytes()).digest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            selected.append(int(index))
            hashes.append(digest.hex().encode("ascii"))
            if len(selected) == args.samples_per_class:
                break
        if len(selected) != args.samples_per_class:
            raise ValueError(f"Not enough distinct nonblank drawings for {category}.")
        indices = np.asarray(selected, dtype=np.int64)
        hashes = np.asarray(hashes, dtype="S64")
        counts = {split: int(args.samples_per_class * ratio) for split, ratio in SPLIT_RATIOS.items()}
        start = 0
        for split, count in counts.items():
            stop = start + count
            buckets[split]["images"].append(images[indices[start:stop]].reshape(-1, 28, 28))
            buckets[split]["labels"].append(np.full(count, label, dtype=np.int64))
            buckets[split]["source_indices"].append(indices[start:stop])
            buckets[split]["image_hashes"].append(hashes[start:stop])
            start = stop
        sources[category] = {
            "url": url, "sha256": checksum(path), "bytes": path.stat().st_size,
            "available_drawings": len(images), "selected_drawings": len(selected),
            "skipped_blank_candidates": blanks, "skipped_duplicate_candidates": duplicates,
        }
        print(f"Selected {category}: {len(selected):,} distinct drawings; {blanks} blank / {duplicates} duplicate candidates skipped", flush=True)

    directory.mkdir(parents=True, exist_ok=True)
    split_metadata = {}
    for split_number, (split, fields) in enumerate(buckets.items()):
        output = directory / split
        output.mkdir(exist_ok=True)
        order = np.random.default_rng(args.seed + 100 + split_number).permutation(sum(map(len, fields["labels"])))
        arrays = {key: np.concatenate(chunks)[order] for key, chunks in fields.items()}
        checksums = {}
        for key, array in arrays.items():
            path = output / f"{key}.npy"
            np.save(path, array, allow_pickle=False)
            checksums[path.name] = checksum(path)
        split_metadata[split] = {
            "count": len(order),
            "per_class": dict(zip(classes, np.bincount(arrays["labels"], minlength=len(classes)).tolist())),
            "file_sha256": checksums,
        }
        if split == "train":
            save_preview(arrays["images"], arrays["labels"], classes, directory / "training_preview.png")

    pretrained = json.loads((ROOT / "models/resnet18-imagenet/config.json").read_text())["pretrained_cfg"]
    manifest = {
        "version": args.version, **settings,
        "class_to_index": {name: index for index, name in enumerate(classes)},
        "split_ratios": SPLIT_RATIOS, "splits": split_metadata,
        "dataset": "Google Quick, Draw! / full NumPy bitmaps",
        "documentation": "https://github.com/googlecreativelab/quickdraw-dataset",
        "license": "CC BY 4.0", "attribution": "The Quick, Draw! Dataset, Google, Inc.",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "sources": sources,
        "sampling": "Seeded random row order per category, selected before an 80/10/10 class-stratified split.",
        "deduplication": "Exact pixel SHA-256 across the entire selected subset. First accepted category owns a duplicate; later occurrences are skipped and replaced. Near-duplicates are not detected.",
        "limitations": "Bitmap files do not expose artist IDs or recognized flags; these are drawing-level, not artist-disjoint splits, with no recognized-only filtering.",
        "preprocessing": {
            "source_shape": [28, 28], "source_dtype": "uint8",
            "background": 0, "ink": "positive values up to 255",
            "input_size": [224, 224], "resize": "bicubic", "augmentation": "none",
            "scratch": {"channels": 1, "mean": [0.5], "std": [0.5]},
            "transfer": {"channels": 3, "mean": pretrained["mean"], "std": pretrained["std"]},
        },
        "numpy_version": np.__version__,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    copy_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {directory}", flush=True)
    for split, details in split_metadata.items():
        print(f"  {split}: {details['count']:,}", flush=True)
    print("No model training was performed.", flush=True)


if __name__ == "__main__":
    main()
