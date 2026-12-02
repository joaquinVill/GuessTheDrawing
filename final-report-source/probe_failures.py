"""Score three fixed bitmap edits and equal-ink controls on CPU."""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from reproduce import CASES, COMPARISON, HERE, PROJECT, RUNS, bitmap, label, load_case_images, read, svg, write_csv

# Coordinates are (x, y) on the original 28 × 28 bitmap.
EDITS = {
    30776: ("Paired horn-like tips", [[(9,7),(7,4),(6,3)], [(19,7),(21,4),(22,3)]]),
    14071: ("Short stalk at lower tip", [[(22,17),(23,16),(25,15),(26,15)]]),
    29379: ("Central flower disk", [[(16,8),(18,8),(19,10),(18,12),(16,12),(15,10),(16,8)]]),
}


def variants(original, strokes):
    overlay = Image.new("L", (28,28))
    for stroke in strokes:
        ImageDraw.Draw(overlay).line(stroke, fill=255, width=1)
    y, x = np.nonzero((np.asarray(overlay) > 0) & (original == 0))
    if not len(x):
        raise ValueError("Edit adds no new ink")
    targeted = original.copy()
    targeted[y,x] = 255
    # Translate the exact new pixels to the nearest blank region at least six pixels away.
    offsets = sorted((dx*dx+dy*dy, dy, dx) for dx in range(-27,28) for dy in range(-27,28)
                     if dx*dx+dy*dy >= 36)
    for _,dy,dx in offsets:
        yy, xx = y+dy, x+dx
        if (yy.min() >= 0 and yy.max() < 28 and xx.min() >= 0 and xx.max() < 28
                and not original[yy,xx].any()):
            control = original.copy()
            control[yy,xx] = 255
            return targeted, control, len(x), dx, dy
    raise ValueError("No blank location fits the control edit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--comparison-dir", type=Path, help="Use a different saved benchmark export")
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    project = args.project.resolve()
    sys.path.insert(0, str(project / "pretrained-brain"))
    import torch
    from evaluate import load_run
    from dataset import create_transform
    from train import checksum

    torch.set_num_threads(2)
    comparison = args.comparison_dir or project / COMPARISON
    benchmark = read(comparison / "comparison.json")
    manifest_path = project / "brain/dataset_manifest.json"
    manifest = read(manifest_path)
    digest = checksum(manifest_path)
    if digest != benchmark["dataset_manifest_sha256"]:
        raise ValueError("Wrong dataset manifest")
    labels = np.load(comparison / "labels.npy", allow_pickle=False)
    images = load_case_images(project, benchmark, labels, prepared=args.comparison_dir is not None)
    rows, edits = [], {}
    for mode, run in RUNS.items():
        model, info = load_run(project / run, mode, manifest, digest, False)
        if info["checkpoint_sha256"] != benchmark["models"][mode]["checkpoint_sha256"]:
            raise ValueError(f"Wrong {mode} checkpoint")
        model.eval()
        transform = create_transform(manifest["preprocessing"][mode])
        classes = manifest["classes"]
        saved = np.load(comparison / f"{mode}_logits.npy", mmap_mode="r")
        for row, true, mistaken in CASES:
            original = images[row]
            edit, control, n, dx, dy = variants(original, EDITS[row][1])
            edits[row] = (original, edit, control)
            batch = torch.stack([transform(Image.fromarray(a)) for a in edits[row]])
            with torch.inference_mode():
                logits = model(batch).double().numpy()
            if not np.allclose(logits[0], saved[row], atol=1e-3, rtol=0):
                raise ValueError(f"Original forward pass disagrees with {mode} export at {row}")
            p = np.exp(logits-logits.max(1,keepdims=True))
            p /= p.sum(1,keepdims=True)
            i, j = map(classes.index,(true,mistaken))
            margins = logits[:,i]-logits[:,j]
            for k, variant in enumerate(("original","targeted","equal-ink control")):
                prediction = int(p[k].argmax())
                rows.append([row,mode,variant,true,mistaken,EDITS[row][0],0 if k==0 else n,dx if k==2 else 0,
                             dy if k==2 else 0,classes[prediction],p[k,prediction],p[k,i],p[k,j],
                             margins[k],margins[k]-margins[0]])
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/"failure-probes.csv", ["row","model","variant","true_class","scratch_error_class","edit",
              "added_pixels","control_dx","control_dy","prediction","confidence","true_probability",
              "scratch_error_probability","true_minus_error_logit","margin_change_vs_original"],rows)
    parts = [label(18,29,"Targeted bitmap edits and equal-ink controls",22)]
    for k,(row,true,_) in enumerate(CASES):
        y = 87 + k*163
        parts.append(label(18,y+32,f"{true.title()} · row {row:,}",16))
        parts.append(label(18,y+57,EDITS[row][0],14))
        for j,(name,pixels) in enumerate(zip(("Original","Targeted","Equal-ink control"),edits[row])):
            x = 235+j*133
            parts.append(label(x,y-8,name,13))
            parts.extend(bitmap(pixels,x,y,4))
    svg(args.out/"failure-probes.svg",645,535,parts)


if __name__ == "__main__":
    main()
