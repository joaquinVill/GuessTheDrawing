"""Rebuild the reduced-budget ablation tables and plots from six saved runs."""
import argparse
import math
import sys
from pathlib import Path
from statistics import mean, stdev

from reproduce import HERE, PROJECT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--runs-dir", type=Path, help="Summarize newly trained and evaluated runs, checking their checkpoints.")
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    study = args.project.resolve() / "ablation-experiments"
    sys.path.insert(0, str(study))
    from summarize import CONDITIONS, collect, save_csv, save_plot

    runs_dir = args.runs_dir or study / "runs"
    rows, histories, protocol = collect(runs_dir, [42, 43], recorded=args.runs_dir is None)
    args.out.mkdir(parents=True, exist_ok=True)
    grouped = []
    for condition in CONDITIONS:
        runs = [row for row in rows if row["condition"] == condition]
        scores = [row["test_top1_pct"] for row in runs]
        differences = [row["paired_delta_pp"] for row in runs]
        grouped.append({"condition": condition, "n": len(runs), "mean_top1_pct": mean(scores),
                        "sample_sd_top1_pp": stdev(scores), "mean_delta_pp": mean(differences),
                        "sample_sd_delta_pp": stdev(differences)})
    save_csv(args.out / "ablation-per-run.csv", rows)
    save_csv(args.out / "ablation-comparison.csv", grouped)
    validation = [(c, [100 * e["validation"]["accuracy"] for e in h], s == 43)
                  for (c, s), h in histories.items()]
    validation_scores = [value for _, values, _ in validation for value in values]
    ticks = range(5 * math.floor(min(validation_scores) / 5) - 5,
                  5 * math.ceil(max(validation_scores) / 5) + 6, 5)
    save_plot(args.out / "ablation-validation.svg", "Validation accuracy by epoch", "Top-1 accuracy (%)",
              ticks, validation, [f"Epoch {i}" for i in range(1, protocol["epochs"] + 1)],
              "Seed 42 solid · Seed 43 dashed")
    test = [(c, [row["test_top1_pct"] for row in rows if row["condition"] == c], False)
            for c in CONDITIONS]
    save_plot(args.out / "ablation-heldout.svg", "Held-out accuracy by seed", "Top-1 accuracy (%)",
              range(67, 75), test, ["Seed 42", "Seed 43"], "50,000 test sketches per run")


if __name__ == "__main__":
    main()
