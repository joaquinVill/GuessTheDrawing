"""Rebuild report tables and SVG figures from the saved benchmark artifacts."""
import argparse
import csv
import json
import math
from html import escape
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
COMPARISON = "pretrained-brain/artifacts/comparison-20261201T182429689448Z"
RUNS = {"scratch": "brain/artifacts/runs/scratch-50",
        "transfer": "pretrained-brain/artifacts/runs/transfer-50"}
CASES = [(30776, "cow", "dog"), (14071, "banana", "moon"), (29379, "flower", "tree")]
COLORS = ("#185c99", "#b84b26")


def read(path):
    return json.loads(path.read_text())


def load_case_images(project, metadata, labels, prepared):
    rows = [row for row, _, _ in CASES]
    if prepared:
        test = project / "brain/data" / metadata["dataset_version"] / "test"
        images = np.load(test / "images.npy", mmap_mode="r", allow_pickle=False)
        if not np.array_equal(labels, np.load(test / "labels.npy", allow_pickle=False)) or len(images) != len(labels):
            raise ValueError("Held-out arrays are misaligned")
        cases = images[rows]
    else:
        cases = np.load(HERE / "failure-bitmaps.npy", allow_pickle=False)
    if cases.shape != (len(rows), 28, 28) or cases.dtype != np.uint8:
        raise ValueError("Invalid failure-case bitmaps")
    return dict(zip(rows, cases))


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def label(x, y, value, size=15, anchor="start", extra=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" {extra}>{escape(str(value))}</text>'


def line(x, y, x2, y2, color="#d7dde4", extra=""):
    return f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" {extra}/>'


def svg(path, width, height, parts):
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#172436">'
        + "\n".join(parts) + "</g></svg>\n", encoding="utf-8"
    )


def heatmap(path, matrix, names, title):
    left, top, cell = 166, 169, 17
    size = len(names) * cell
    parts = [label(18, 26, title, 21), label(left + size / 2, 52, "Predicted class", 15, "middle"),
             label(15, 150, "True class", 14),
             label(left, top + size + 34, "Shared log count scale    0 → 1 → 10 → 100 → 1,000", 15)]
    for k, name in enumerate(names):
        x, y = left + cell * (k + .5), top + cell * (k + .5) + 4
        parts += [label(left - 6, y, name, 12, "end"),
                  label(x, top - 5, name, 12, extra=f'transform="rotate(-65 {x} {top - 5})"')]
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            t = math.log1p(int(count)) / math.log1p(1000)
            fill = f"rgb({round(249-214*t)},{round(251-169*t)},{round(255-104*t)})"
            parts.append(f'<rect x="{left+j*cell}" y="{top+i*cell}" width="{cell}" height="{cell}" fill="{fill}">'
                         f'<title>{escape(names[i])} → {escape(names[j])}: {count}</title></rect>')
    for k, count in enumerate([0, 1, 10, 100, 1000]):
        t = math.log1p(count) / math.log1p(1000)
        fill = f"rgb({round(249-214*t)},{round(251-169*t)},{round(255-104*t)})"
        parts += [f'<rect x="{left + k*70}" y="{top+size+45}" width="18" height="15" fill="{fill}" stroke="#d7dde4"/>',
                  label(left+22+k*70, top+size+57, count, 12)]
    svg(path, left + size + 25, top + size + 73, parts)


def loss_curves(path, histories, metadata):
    parts = [label(24, 32, "Training and validation cross-entropy", 22),
             label(24, 56, "Shared loss scale · dashed line marks the selected epoch", 14)]
    for panel, (mode, history) in enumerate(histories.items()):
        left, top, width, height = 72 + panel * 530, 106, 445, 280
        def x(epoch):
            return left + (epoch - 1) / (len(history) - 1) * width
        def y(loss):
            return top + (1 - loss) * height
        parts += [label(left, top - 15, "Scratch ResNet-18" if mode == "scratch" else "Frozen-feature ResNet-18", 17),
                  label(left + width/2, top + height + 51, "Completed epoch", anchor="middle")]
        for tick in np.linspace(0, 1, 6):
            parts += [line(left, y(tick), left+width, y(tick)), label(left-9, y(tick)+4, f"{tick:.1f}", 12, "end")]
        for epoch in ([1, 3, 6, 9] if len(history) == 9 else [1, 5, 10, 15, 20, 25, 30]):
            parts.append(label(x(epoch), top+height+20, epoch, 12, "middle"))
        selected = metadata[mode]["selected_epoch"]
        parts.append(line(x(selected), top, x(selected), top+height, "#566171", 'stroke-dasharray="4 4"'))
        for name, color in zip(("train", "validation"), COLORS):
            points = " ".join(f'{x(r["epoch"]):.2f},{y(r[name]["loss"]):.2f}' for r in history)
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    for k, (name, color) in enumerate(zip(("Training", "Validation"), COLORS)):
        left = 72 + k*150
        parts += [line(left, 463, left+25, 463, color, 'stroke-width="3"'), label(left+33, 468, name)]
    svg(path, 1100, 490, parts)


def reliability(path, bins_by_model):
    parts = [label(25, 31, "Top-label reliability · 15 equal-width bins", 21),
             label(25, 55, "Marker area scales with bin count. Empty bins are omitted.", 14)]
    for panel, (mode, bins) in enumerate(bins_by_model.items()):
        x0, y0, size = 70 + panel*416, 390, 285
        parts += [label(x0, 88, mode.title(), 17),
                  label(x0 + size/2, 433, "Mean softmax confidence", anchor="middle"),
                  label(x0, 454, "Y axis · observed top-1 accuracy", 13)]
        for tick in np.linspace(0, 1, 6):
            x, y = x0+size*tick, y0-size*tick
            parts += [line(x0, y, x0+size, y), line(x,y0,x,y0-size),
                      label(x,y0+17,f"{tick:.1f}",12,"middle"), label(x0-8,y+4,f"{tick:.1f}",12,"end")]
        parts.append(line(x0,y0,x0+size,y0-size,"#566171",'stroke-dasharray="5 4"'))
        for _, _, n, confidence, accuracy in bins:
            if n:
                parts.append(f'<circle cx="{x0+size*confidence}" cy="{y0-size*accuracy}" r="{max(2, 15*math.sqrt(n/40023))}" '
                             f'fill="{COLORS[panel]}" fill-opacity=".65"><title>n={n}, confidence={confidence:.4f}, accuracy={accuracy:.4f}</title></circle>')
    svg(path, 835, 475, parts)


def bitmap(image, x, y, scale=5):
    parts = [f'<rect x="{x}" y="{y}" width="{28*scale}" height="{28*scale}" fill="#101820"/>']
    for row, col in np.argwhere(image > 0):
        parts.append(f'<rect x="{x+col*scale}" y="{y+row*scale}" width="{scale}" height="{scale}" '
                     f'fill="white" opacity="{image[row,col]/255:.4f}"/>')
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--comparison-dir", type=Path, help="Use a different saved benchmark export")
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    source = args.comparison_dir or args.project / COMPARISON
    metadata = read(source / "comparison.json")
    models = metadata["models"]
    names = metadata["class_names"]
    labels = np.load(source / "labels.npy")
    images = load_case_images(args.project, metadata, labels, prepared=args.comparison_dir is not None)
    with (HERE / "human-trials.csv").open(newline="") as file:
        trials = list(csv.DictReader(file))
    prompts = [r["target"] for r in trials]
    if len(prompts) != len(set(prompts)):
        raise ValueError("Expected one trial per prompt")
    matched = np.isin(labels, [names.index(prompt) for prompt in prompts])
    bins_by_model, summaries, histories, matrices, cases, thresholds = {}, [], {}, {}, [], []
    for mode, run in RUNS.items():
        recorded = models[mode]
        history = histories[mode] = read(args.project / run / "history.json")
        timing = read(args.project / run / "summary.json")["elapsed_seconds_completed_epochs"]
        logits = np.load(source / f"{mode}_logits.npy").astype(np.float64)
        if logits.shape != (len(labels), len(names)) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid {mode} logits")
        shifted = logits - logits.max(1, keepdims=True)
        weights = np.exp(shifted)
        probabilities = weights / weights.sum(1, keepdims=True)
        predictions = logits.argmax(1)
        confidence = probabilities.max(1)
        correct = predictions == labels
        top5 = (np.argsort(-logits, axis=1, kind="stable")[:, :5] == labels[:, None]).any(1)
        loss = (-shifted[np.arange(len(labels)), labels] + np.log(weights.sum(1))).mean()
        if not np.allclose([correct.mean(), top5.mean(), loss, timing],
                           [recorded["top1_accuracy"], recorded["top5_accuracy"],
                            recorded["cross_entropy"], recorded["training_seconds"]], atol=1e-6, rtol=0):
            raise ValueError(f"Metrics disagree with recorded {mode} evaluation")
        matrix = matrices[mode] = np.bincount(len(names)*labels + predictions, minlength=len(names)**2).reshape(len(names),len(names))
        heatmap(out / f"confusion-{mode}.svg", matrix, names, f"{mode.title()} · held-out confusion matrix")
        for suffix, values in [("counts", matrix), ("row-percent", 100*matrix/matrix.sum(1,keepdims=True))]:
            write_csv(out / f"confusion-{mode}-{suffix}.csv", ["true_class / predicted_class", *names],
                      ([name, *row] for name,row in zip(names,values)))
        write_csv(out / f"per-class-{mode}.csv", ["class", "support", "correct", "recall_percent"],
                  ((name, row.sum(), row[i], 100*row[i]/row.sum()) for i,(name,row) in enumerate(zip(names,matrix))))
        bins = []
        edges = np.linspace(0, 1, 16)
        indices = np.clip(np.searchsorted(edges,confidence,side="right")-1,0,14)
        for k, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            mask = indices == k
            n = int(mask.sum())
            bins.append((low, high, n, confidence[mask].mean() if n else None, correct[mask].mean() if n else None))
        bins_by_model[mode] = bins
        ece = sum(n*abs(c-a) for _,_,n,c,a in bins if n)/len(labels)
        write_csv(out / f"calibration-{mode}.csv", ["lower", "upper", "count", "mean_confidence", "accuracy"], bins)
        summaries.append([mode, len(labels), correct.sum(), top5.sum(), 100*correct.mean(), 100*top5.mean(), loss,
                          ece, recorded["selected_epoch"],len(history),timing,timing/len(history),
                          recorded["evaluation_seconds"], 100*correct[matched].mean(), 100*top5[matched].mean()])
        for cutoff in (.8,.9,.95,.99):
            mask = confidence >= cutoff
            thresholds.append([mode, cutoff, mask.sum(), mask.mean(), correct[mask].mean(), confidence[mask].mean()])
        for row, true, mistaken in CASES:
            if names[labels[row]] != true or (mode == "scratch" and names[predictions[row]] != mistaken):
                raise ValueError(f"Case row {row} does not match source")
            cases.append([row, mode, true, names[predictions[row]], confidence[row],
                          probabilities[row,names.index(true)], probabilities[row,names.index(mistaken)]])
    write_csv(out/"benchmark.csv", ["model","n","top1_correct","top5_correct","top1_percent","top5_percent","loss","ece",
              "selected_epoch","epochs","training_seconds","seconds_per_epoch","evaluation_seconds",
              "prompt_matched_top1_percent","prompt_matched_top5_percent"], summaries)
    scratch, frozen = summaries
    write_csv(out/"benchmark-gaps.csv", ["metric","subtraction","difference"],
              [("top1_pp","scratch minus frozen",scratch[4]-frozen[4]),
               ("top5_pp","scratch minus frozen",scratch[5]-frozen[5]),
               ("training_seconds","frozen minus scratch",frozen[10]-scratch[10]),
               ("seconds_per_epoch","scratch minus frozen",scratch[11]-frozen[11])])
    write_csv(out/"confidence-thresholds.csv", ["model","threshold","count","coverage","accuracy","mean_confidence"],thresholds)
    pairs = [(a,b,*[int(m[i,j]) for m in matrices.values()])
             for i,a in enumerate(names) for j,b in enumerate(names) if i!=j]
    write_csv(out/"confusion-pairs.csv", ["true","predicted","scratch_count","transfer_count"],
              sorted(pairs,key=lambda p: -sum(p[2:])))
    write_csv(out/"loss-history.csv", ["model","epoch","train_loss","validation_loss","train_accuracy","validation_accuracy","seconds"],
              ((m,r["epoch"],r["train"]["loss"],r["validation"]["loss"],r["train"]["accuracy"],r["validation"]["accuracy"],r["seconds"])
               for m,h in histories.items() for r in h))
    loss_curves(out/"loss-curves.svg", histories, models)
    reliability(out/"reliability.svg", bins_by_model)
    write_csv(out/"failure-cases.csv", ["row","model","true","prediction","confidence","true_probability","scratch_error_class_probability"], cases)
    parts = [label(20,28,"Three held-out scratch model errors",22)]
    for k,(row,true,_) in enumerate(CASES):
        x = 20 + k*273
        parts.extend(bitmap(images[row],x,50))
        parts.append(label(x,212,f"Row {row:,} · true class {true}",14))
        for n,c in enumerate(c for c in cases if c[0]==row):
            parts.append(label(x,235+n*21,f"{c[1].title()} · {c[3]} ({c[4]:.2%})",14))
    svg(out/"failure-gallery.svg",825,282,parts)
    live = []
    for participant in sorted({r["trial_id"].split("-")[0] for r in trials})+["all"]:
        group = [r for r in trials if participant=="all" or r["trial_id"].startswith(participant+"-")]
        scores = [float(r["confidence_percent"]) for r in group]
        counts = [sum(int(r[f"top{k}_correct"]) for r in group) for k in (1,5)]
        live.append([participant,len(group),*counts,*[100*c/len(group) for c in counts],np.mean(scores),
                     np.median(scores),min(scores),max(scores),scores.count(100)])
    write_csv(out/"human-summary.csv", ["participant","n","top1_correct","top5_correct","top1_percent","top5_percent",
              "mean_confidence_percent","median_confidence_percent","min_confidence_percent","max_confidence_percent","displayed_at_100"],live)
    write_csv(out/"human-gaps.csv", ["comparison","test_n","live_n","test_top1_percent","test_top5_percent",
              "live_top1_percent","live_top5_percent","test_minus_live_top1_pp","test_minus_live_top5_pp","provenance"],
              ((which,n,len(trials),t1,t5,*live[-1][4:6],t1-live[-1][4],t5-live[-1][5],"conditional: session checkpoint unverified")
               for which,n,t1,t5 in [("full",len(labels),scratch[4],scratch[5]),
                                      ("prompt-matched, 50-way",matched.sum(),scratch[-2],scratch[-1])]))


if __name__ == "__main__":
    main()
