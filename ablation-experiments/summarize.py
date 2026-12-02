"""Build the ablation tables, figures and report from completed run artifacts."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from ablation_train import CONDITIONS, ROOT, checksum

LABELS = {"reference": "Frozen reference", "augmentation": "Affine augmentation", "dropout": "Feature dropout"}
COLORS = {"reference": "#334155", "augmentation": "#036b81", "dropout": "#a64412"}


def read_json(path):
    return json.loads(path.read_text())


def collect(root, seeds, *, recorded=False):
    rows, histories = [], {}
    common = None
    for condition, (augment, dropout) in CONDITIONS.items():
        for seed in seeds:
            run = root / f"{condition}-seed-{seed}"
            config = read_json(run / "config.json")
            summary = read_json(run / "summary.json")
            test = read_json(run / "test-metrics.json")
            history = read_json(run / "history.json")
            if (summary["status"] != "completed" or len(history) != config["epochs"]
                    or (config["condition"], config["seed"], config["augmentation"], config["dropout"])
                    != (condition, seed, augment, dropout)):
                raise ValueError(f"Incomplete or mismatched run: {run}")
            selected = min(history, key=lambda epoch: epoch["validation"]["loss"])
            if selected["epoch"] != summary["best_epoch"]:
                raise ValueError(f"Wrong selected epoch: {run}")
            checkpoint = run / "best.pt"
            if (checkpoint.is_file() or not recorded) and test["checkpoint_sha256"] != checksum(checkpoint):
                raise ValueError(f"Checkpoint hash does not match {run}")
            if (test["dataset_manifest_sha256"] != config["manifest_sha256"]
                    or test["samples"] != 50000 or test["split"] != "test"):
                raise ValueError(f"Held-out artifacts do not match {run}")
            comparable = {k: v for k, v in config.items()
                          if k not in ("condition", "augmentation", "affine", "dropout", "seed")}
            if common is None:
                common = comparable
            if comparable != common:
                raise ValueError(f"Protocol mismatch: {run}")
            rows.append({
                "condition": condition, "seed": seed, "best_epoch": selected["epoch"],
                "validation_top1_pct": 100 * selected["validation"]["accuracy"],
                "test_top1_pct": 100 * test["top1_accuracy"], "test_top5_pct": 100 * test["top5_accuracy"],
                "test_cross_entropy": test["cross_entropy"], "training_seconds": summary["elapsed_seconds"],
                "test_samples": test["samples"], "checkpoint_sha256": test["checkpoint_sha256"],
            })
            histories[condition, seed] = history
    refs = {row["seed"]: row["test_top1_pct"] for row in rows if row["condition"] == "reference"}
    for row in rows:
        row["paired_delta_pp"] = row["test_top1_pct"] - refs[row["seed"]]
    return rows, histories, common


def save_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(path, title, ylabel, ticks, series, xlabels, caption):
    left, right, top, bottom = 82, 604, 60, 336
    def x(i):
        return left + (right - left) * (i + 0.5) / len(xlabels)

    def y(value):
        return bottom - (value - ticks[0]) * (bottom - top) / (ticks[-1] - ticks[0])

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="640" height="438" viewBox="0 0 640 438">',
           '<rect width="640" height="438" fill="white"/>',
           '<g font-family="system-ui, sans-serif" fill="#172033" font-size="14">',
           f'<text x="320" y="32" text-anchor="middle" font-size="20" font-weight="bold">{title}</text>',
           f'<text x="19" y="198" transform="rotate(-90 19 198)" text-anchor="middle">{ylabel}</text>']
    for tick in ticks:
        svg += [f'<path d="M{left},{y(tick)} H{right}" stroke="#dbe3ea"/>',
                f'<text x="{left - 9}" y="{y(tick) + 5}" text-anchor="end">{tick:g}</text>']
    for index, label in enumerate(xlabels):
        svg.append(f'<text x="{x(index)}" y="362" text-anchor="middle">{label}</text>')
    for condition, values, dashed in series:
        color = COLORS[condition]
        points = [(x(i), y(value)) for i, value in enumerate(values)]
        coords = " ".join(f"{px:.2f},{py:.2f}" for px, py in points)
        dash = 'stroke-dasharray="6 5"' if dashed else ""
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2" {dash}/>')
        svg.extend(f'<circle cx="{px}" cy="{py}" r="4" fill="{color}"/>' for px, py in points)
    for i, condition in enumerate(CONDITIONS):
        svg.append(f'<text x="{85 + i * 170}" y="402" fill="{COLORS[condition]}">{LABELS[condition]}</text>')
    svg.append(f'<text x="320" y="426" text-anchor="middle" font-size="12">{caption}</text></g></svg>')
    path.write_text("\n".join(svg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--seeds", type=int, nargs=2, default=[42, 43], choices=[42, 43])
    args = parser.parse_args()
    if args.seeds != [42, 43]:
        parser.error("Use the prespecified paired seeds 42 43.")
    rows, histories, protocol = collect(args.runs_dir, args.seeds)
    grouped = []
    for condition in CONDITIONS:
        runs = [row for row in rows if row["condition"] == condition]
        scores = [row["test_top1_pct"] for row in runs]
        differences = [row["paired_delta_pp"] for row in runs]
        grouped.append({"condition": condition, "n": len(runs), "mean_top1_pct": mean(scores),
                        "sample_sd_top1_pp": stdev(scores), "mean_delta_pp": mean(differences),
                        "sample_sd_delta_pp": stdev(differences)})
    save_csv(ROOT / "per-run.csv", rows)
    save_csv(ROOT / "comparison.csv", grouped)
    validation_series = [(c, [100 * e["validation"]["accuracy"] for e in h], s == 43)
                         for (c, s), h in histories.items()]
    validation_scores = [value for _, values, _ in validation_series for value in values]
    validation_ticks = range(5 * math.floor(min(validation_scores) / 5) - 5,
                             5 * math.ceil(max(validation_scores) / 5) + 6, 5)
    save_plot(ROOT / "validation.svg", "Validation accuracy by epoch", "Top-1 accuracy (%)",
              validation_ticks, validation_series,
              [f"Epoch {i}" for i in range(1, protocol["epochs"] + 1)], "Seed 42 solid · Seed 43 dashed")
    test_scores = [row["test_top1_pct"] for row in rows]
    test_ticks = range(2 * math.floor(min(test_scores) / 2) - 2,
                       2 * math.ceil(max(test_scores) / 2) + 3, 2)
    save_plot(ROOT / "paired-test.svg", "Held-out accuracy by seed", "Top-1 accuracy (%)",
              test_ticks, [(c, [r["test_top1_pct"] for r in rows if r["condition"] == c], False)
                           for c in CONDITIONS], ["Seed 42", "Seed 43"], "50,000 test sketches per run")

    test = read_json(args.runs_dir / "reference-seed-42" / "test-metrics.json")
    total = sum(row["training_seconds"] for row in rows)
    lines = [
        "# Frozen ResNet-18 ablation results", "",
        f"All six runs completed on {protocol['device'].upper()}. Each selected checkpoint was evaluated on "
        "the same 50,000 held-out Quick, Draw! sketches.", "",
        "| Condition | Runs | Test top-1 mean ± sample SD | Paired change vs reference, mean ± sample SD |",
        "|---|---:|---:|---:|",
    ]
    for row in grouped:
        delta = "—" if row["condition"] == "reference" else f"{row['mean_delta_pp']:+.3f} ± {row['sample_sd_delta_pp']:.3f} pp"
        lines.append(f"| {LABELS[row['condition']]} | {row['n']} | {row['mean_top1_pct']:.3f}% ± "
                     f"{row['sample_sd_top1_pp']:.3f} pp | {delta} |")
    lines += ["", "| Condition | Seed | Best epoch | Validation top-1 | Test top-1 | Test top-5 | Test loss | Paired Δ | Train s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {LABELS[row['condition']]} | {row['seed']} | {row['best_epoch']} | "
                     f"{row['validation_top1_pct']:.2f}% | {row['test_top1_pct']:.3f}% | {row['test_top5_pct']:.3f}% | "
                     f"{row['test_cross_entropy']:.4f} | {row['paired_delta_pp']:+.3f} pp | {row['training_seconds']:.1f} |")
    for condition in ("augmentation", "dropout"):
        deltas = [r["paired_delta_pp"] for r in rows if r["condition"] == condition]
        lines += ["", f"{LABELS[condition]} changed test top-1 by {deltas[0]:+.3f} pp at seed 42 "
                  f"and {deltas[1]:+.3f} pp at seed 43."]
    lines += [
        "", "## Protocol and limits", "",
        "Each run trained a new linear head for five epochs with AdamW on a frozen ImageNet ResNet-18. "
        "The fixed split manifest selected 250 training and 50 validation sketches per class. The reference "
        "used neither affine augmentation nor dropout. The augmentation run applied training-only affine jitter "
        "(±10° rotation, up to 7% translation per axis, scale 0.92–1.08). The dropout run applied p=0.3 to pooled "
        "features during training. Checkpoints were selected by minimum validation cross-entropy.",
        "", f"Measured training time across the six runs was {total / 60:.2f} minutes, including validation and "
        f"checkpoint writes. The shared test pass took {test['shared_evaluation_seconds']:.1f} seconds, plus "
        f"{test['evaluation_setup_seconds']:.1f} seconds of setup. The evaluator verified identical frozen "
        "backbone tensors and reused each test batch’s pooled features for all classifier heads.",
        "", "Two seeds give only a coarse estimate of run-to-run variation. Results apply to the fixed, "
        "reduced training subset and five-epoch frozen-feature protocol. The subset uses the first examples per class "
        "from the shuffled prepared partitions, so the reported spread holds dataset membership fixed. "
        "The historical full-data scratch/frozen comparison "
        "still has one seed per recipe.",
        "", "## Artifacts", "",
        "- [Per-run metrics](ablation-experiments/per-run.csv) and [paired aggregate table](ablation-experiments/comparison.csv)",
        "- [Held-out accuracy by seed](ablation-experiments/paired-test.svg) and [validation curves](ablation-experiments/validation.svg)",
        "- [Run directories](ablation-experiments/runs) contain selected checkpoints, configurations, histories, timings and test metrics.",
        "- [Fixed subset indices](ablation-experiments/subset-manifest.json) and [training protocol](ablation-preparation-results.md)",
        "", "The commands below show how the shared test pass was generated. For a fresh evaluation, copy the "
        "checkpoint, config and summary files to new run directories and substitute those paths. The last command "
        "regenerates the tables and figures from the saved test metrics.",
        "", "```bash",
        "brain/.venv/bin/python ablation-experiments/evaluate.py --device mps \\",
        "  --run-dir ablation-experiments/runs/reference-seed-42 \\",
        "  --run-dir ablation-experiments/runs/augmentation-seed-42 \\",
        "  --run-dir ablation-experiments/runs/dropout-seed-42 \\",
        "  --run-dir ablation-experiments/runs/reference-seed-43 \\",
        "  --run-dir ablation-experiments/runs/augmentation-seed-43 \\",
        "  --run-dir ablation-experiments/runs/dropout-seed-43",
        "brain/.venv/bin/python ablation-experiments/summarize.py",
        "```",
    ]
    (ROOT.parent / "ablation-results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
