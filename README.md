# DoodleLens · Guess My Drawing

DoodleLens is the COSC 581 Project 4 Variant A drawing exhibit. Draw a sketch on the canvas and a scratch-trained ResNet-18 will rank its five best guesses and show a Grad-CAM overlay for the leading class. The app recognizes the 50 Quick, Draw! categories listed in [brain/classes.json](brain/classes.json). The browser, API proxy and CPU model all run on the same computer.

## Setup

Use a native Apple silicon macOS environment with CPython 3.12.14 and Node.js 26.13.0 with npm 11.20.0. This is the reference environment for these instructions. Training was measured on an Apple M5 with 24 GB unified memory using MPS. The demo and the published main-model evaluation use CPU. The training and evaluation scripts assume a POSIX shell and filesystem.

### From the submission ZIP

Extract the ZIP and open the extracted project root. The ZIP should include both full trained checkpoints. Git LFS is only needed for the Git clone route.

When preparing the submission ZIP, use a local checkout with the full checkpoints and exclude `.git/`, installed dependencies and generated outputs. GitHub's default **Download ZIP** may include only the scratch checkpoint's LFS pointer.

### From a Git clone

If using Homebrew, install Git LFS with `brew install git-lfs`, then run `git lfs install` before cloning. From the cloned repository root, run `git lfs pull` while online to fetch the scratch checkpoint.

### Verify the checkpoints and install dependencies

From the project root, verify that both full checkpoints are present. Both paths should report `OK`.

```sh
shasum -a 256 -c <<'EOF'
fb57b3fe9898537eb69a9dd95625467c5ba4a09d75dfad3c7ffe11398b7eea95  brain/artifacts/runs/scratch-50/best.pt
83d52c108a06efa58034dd27d18e704951eaa4031bfea8076597c3fde28fbf76  pretrained-brain/artifacts/runs/transfer-50/best.pt
EOF
```

Install the Python and Node dependencies from the same directory. The initial package downloads need internet access.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
npm --prefix api ci --no-audit
npm --prefix frontend ci --no-audit
npm --prefix api run build
npm --prefix frontend run build
```

## Run the demo offline

After setup, run these commands in three terminals, each from the repository root. Ports 8000, 3001 and 5173 should be free.

```sh
.venv/bin/python brain/serve.py
```

```sh
npm --prefix api start
```

```sh
npm --prefix frontend run preview -- --host 127.0.0.1 --port 5173 --strictPort
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). Draw with a mouse, trackpad or finger and pause briefly to see the guesses and overlay. **Undo** removes the last stroke. **Clear Canvas** resets the drawing and results. The browser sends predictions through the local API at `127.0.0.1:3001`. The inference service loads the included `brain/artifacts/runs/scratch-50/best.pt` (epoch 4) and reports readiness at [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health). The demo needs only the installed dependencies, the app and the supplied checkpoint.

## Rebuild the report tables and figures

Run these from the repository root after setup. The saved records and included checkpoints are sufficient for these commands, even with the network disconnected.

```sh
.venv/bin/python final-report-source/reproduce.py --out outputs/report
.venv/bin/python final-report-source/reproduce_ablations.py --out outputs/report
.venv/bin/python final-report-source/probe_failures.py --out outputs/report
```

| Command | Inputs and outputs |
| --- | --- |
| `reproduce.py` | Recomputes top-1, top-5, loss, full confusion matrices, class recalls, confidence thresholds and 15-bin calibration from the two aligned 50,000-row logit arrays and shared labels. Reads the original histories and timing records for the benchmark table and learning curves. Also rebuilds the failure gallery and tabulates the 30 anonymous live trials, including the prompt-matched comparison. |
| `reproduce_ablations.py` | Reads the original configurations, histories, summaries and saved held-out scores for the reference, affine augmentation and feature dropout at seeds 42 and 43. Recomputes mean, sample SD, paired changes and plots. The saved score records identify the original checkpoints by SHA-256. |
| `probe_failures.py` | Replays the three original errors, targeted edits and equal-ink controls against both included checkpoints. The packaged bitmaps are zero-based test rows 30776 (cow), 14071 (banana) and 29379 (flower), in that order. The output CSV can be checked against [the original measured probe scores](final-report-source/failure-probes-recorded.csv). Small floating-point differences can occur across PyTorch builds. |

Training times are the original completed-epoch wall times. The full-data benchmark has one run per recipe. The sample SDs describe the reduced-budget ablation runs. The live study records score arithmetic for 30 trials from three participants, with ten prediction names supplied by evaluator confirmation. The original live drawings are unavailable and the session checkpoint is unverified, so the linked comparison remains conditional.

## Prepare data for fresh scoring or training

This step downloads the 50 original Quick, Draw! bitmap files into `brain/data/raw_numpy/`. The pinned class order, URLs, source checksums and split checksums are in [brain/dataset_manifest.json](brain/dataset_manifest.json). Seed 42 selects 10,000 distinct nonblank drawings per class and partitions them into 8,000 training, 1,000 validation and 1,000 test drawings per class.

```sh
mkdir -p outputs
.venv/bin/python brain/prepare_data.py --version quickdraw-50-v1 --samples-per-class 10000 \
  --seed 42 --manifest-copy outputs/prepared-manifest.json
cmp brain/dataset_manifest.json brain/data/quickdraw-50-v1/manifest.json
```

The `cmp` command should be silent. If it reports a difference, compare the prepared manifest and the frozen manifest before proceeding. The evaluators check data and run identity.

### Rescore the two main checkpoints

Use the prepared data and both included `best.pt` checkpoints. The original CPU evaluation loops took about 14 and 16 minutes.

```sh
.venv/bin/python pretrained-brain/evaluate.py --dataset-version quickdraw-50-v1 --device cpu \
  --scratch-run brain/artifacts/runs/scratch-50 \
  --transfer-run pretrained-brain/artifacts/runs/transfer-50 \
  --output-dir outputs/held-out
.venv/bin/python final-report-source/reproduce.py \
  --comparison-dir outputs/held-out --out outputs/rescored-report
.venv/bin/python final-report-source/probe_failures.py \
  --comparison-dir outputs/held-out --out outputs/rescored-report
```

### Recreate the training runs

Use the prepared data. The initialization command regenerates the seed-42 scratch starting weights and downloads the frozen ResNet-18 initialization from the pinned Apache-2.0 timm revision in [source.json](brain/models/resnet18-imagenet/source.json). It needs internet access for the pretrained weight download. Verify the two pretrained reference files before training.

```sh
.venv/bin/python brain/initialize_models.py
shasum -a 256 -c <<'EOF'
80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612  brain/models/resnet18-imagenet/model.safetensors
a15887d36094642dbffa237f2c7b66101d7f8ab704c45981b9fafb107cd99d28  brain/models/resnet18-imagenet/config.json
EOF
```

For scratch-only training, `.venv/bin/python brain/initialize_models.py --skip-reference` creates the scratch starting weights offline. The original completed epochs took about 6 h 59 min for scratch and 7 h 3 min for frozen transfer on MPS. Use fresh output directories for each rerun. Fresh training results and timings can vary.

```sh
.venv/bin/python brain/train.py --run-dir outputs/scratch --dataset-version quickdraw-50-v1 \
  --device mps --seed 42 --epochs 30 --patience 5 --max-hours 12 --batch-size 32 \
  --learning-rate 0.001 --weight-decay 0.0001
.venv/bin/python pretrained-brain/train.py --run-dir outputs/frozen --dataset-version quickdraw-50-v1 \
  --device mps --seed 42 --epochs 30 --patience 5 --max-hours 12 --batch-size 32 \
  --learning-rate 0.001 --weight-decay 0.0001
```

The ablation recipe uses the fixed subset indices in `ablation-experiments/subset-manifest.json`. It regenerates six checkpoints locally, then evaluates all six heads against the full test split in a shared pass. Original MPS training took about 17.6 minutes across all six runs. Shared evaluation took about 107 seconds.

```sh
.venv/bin/python ablation-experiments/ablation_train.py --condition reference --seed 42 --prepare
for condition in reference augmentation dropout; do
  for seed in 42 43; do
    .venv/bin/python ablation-experiments/ablation_train.py --condition "$condition" --seed "$seed" \
      --train-per-class 250 --validation-per-class 50 --epochs 5 --batch-size 32 --device mps \
      --output-dir "outputs/ablations/$condition-seed-$seed" || exit 1
  done
done
.venv/bin/python ablation-experiments/evaluate.py --device mps \
  --run-dir outputs/ablations/reference-seed-42 --run-dir outputs/ablations/reference-seed-43 \
  --run-dir outputs/ablations/augmentation-seed-42 --run-dir outputs/ablations/augmentation-seed-43 \
  --run-dir outputs/ablations/dropout-seed-42 --run-dir outputs/ablations/dropout-seed-43
.venv/bin/python final-report-source/reproduce_ablations.py \
  --runs-dir outputs/ablations --out outputs/ablations-report
```

## Borrowed components

The component list corresponds to Appendix A of the separately submitted report. The lint tools are credited for their use during development. The three packaged bitmap examples are from The Quick, Draw! Dataset, Google, Inc. The probe script adds ink to copies for the targeted and control variants.

| Component | Source | License or credit |
| --- | --- | --- |
| Quick, Draw! bitmaps and displayed examples | [Google Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Sketch renderer geometry | [Quick, Draw! issue #19, HalfdanJ comment](https://github.com/googlecreativelab/quickdraw-dataset/issues/19#issuecomment-402247262) | Geometry reference for the canvas adapter |
| ResNet-18 and Grad-CAM methods | [He et al.](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html), [Selvaraju et al.](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html) | Methods cited |
| Frozen ImageNet weights | [timm/resnet18.a1_in1k at revision 491b427b45c94c7fb0e78b5474cc919aff584bbf](https://huggingface.co/timm/resnet18.a1_in1k/tree/491b427b45c94c7fb0e78b5474cc919aff584bbf), [training recipe](https://arxiv.org/abs/2110.00476) | [Apache-2.0](brain/models/resnet18-imagenet/LICENSE) |
| PyTorch, torchvision | [PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision) | BSD-3-Clause (project) |
| timm, safetensors, huggingface_hub | [timm](https://github.com/huggingface/pytorch-image-models), [safetensors](https://github.com/huggingface/safetensors), [huggingface_hub](https://github.com/huggingface/huggingface_hub) | Apache-2.0 |
| NumPy, Pillow | [NumPy](https://github.com/numpy/numpy), [Pillow](https://github.com/python-pillow/Pillow) | BSD-3-Clause, MIT-CMU |
| FastAPI, Pydantic, Uvicorn | [FastAPI](https://github.com/fastapi/fastapi), [Pydantic](https://github.com/pydantic/pydantic), [Uvicorn](https://github.com/Kludex/uvicorn) | MIT, MIT, BSD-3-Clause |
| React and React DOM | [React](https://github.com/facebook/react) | MIT |
| Konva and React Konva | [Konva](https://github.com/konvajs/konva), [React Konva](https://github.com/konvajs/react-konva) | MIT |
| Express | [Express](https://github.com/expressjs/express) | MIT |
| Vite, React plugin, tsx | [Vite](https://github.com/vitejs/vite), [Vite React plugin](https://github.com/vitejs/vite-plugin-react), [tsx](https://github.com/privatenumber/tsx) | MIT |
| ESLint and React/TypeScript lint tooling | [ESLint](https://github.com/eslint/eslint), [React hooks tooling](https://github.com/facebook/react/tree/main/packages/eslint-plugin-react-hooks), [React Fast Refresh tooling](https://github.com/ArnaudBarre/eslint-plugin-react-refresh), [typescript-eslint](https://github.com/typescript-eslint/typescript-eslint) | MIT |
| TypeScript | [TypeScript](https://github.com/microsoft/TypeScript) | Apache-2.0 |
