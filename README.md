# SFE-Net

Spatial–Frequency Enhanced Network for small-object detection in aerial imagery.
This repository contains a local Ultralytics fork with an RT-DETR training pipeline, RXFA backbone, CSP-ECK fusion and a decoder with Gaussian position relations.

[中文复现指南](docs/REPRODUCE_CN.md) · [Model definition](ultralytics/cfg/models/rt-detr/rt-detr/rtdetr-C2f-RCB-SOEP-repc3.yaml) · [Ablation variants](sfe_variants.py)

This is a source release. Supply your own datasets. Training starts from random initialization. Checkpoints, predictions and training logs stay on your machine.

## 1. Install and check the local package

Run from the repository root on Linux. The CPU checks used Python 3.10, PyTorch 2.11.0 and torchvision 0.26.0. For GPU training use a compatible PyTorch build for your driver. Use an isolated environment so that the local `ultralytics` package is imported.

```bash
git clone https://github.com/FY2hang/SFE-Net.git
cd SFE-Net
conda create -n sfe python=3.10 -y
conda activate sfe
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-sfe.txt
python -c "import torch, ultralytics; print(ultralytics.__file__, torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
```

The import path should end in `SFE-Net/ultralytics/__init__.py`. Keep the CUDA-enabled PyTorch build for CPU checks on Linux because some bundled modules import Triton. Newly generated training checkpoints contain Python model objects. Load only checkpoints you trust.

## 2. Check the pipeline without a dataset

Use an empty output directory for every run. This example creates four toy images per split, runs a short training job and reloads the checkpoint. The splits reuse the same toy inputs. These checks have no benchmark interpretation.

```bash
python tests/make_fixture.py
python train.py --root datasets/toy --output runs/toy --epochs 1 --batch 2 --workers 0 --imgsz 160 --warmup-steps 0 --device cpu
python evaluate.py --root datasets/toy --weights runs/toy/fit/weights/best.pt --output runs/toy-eval --imgsz 160 --workers 0 --device cpu
python detect.py --weights runs/toy/fit/weights/best.pt --source datasets/toy/images/test/toy0.png --output runs/toy-pred --imgsz 160 --device cpu
```

## 3. Prepare the datasets

Use unmodified split membership and **horizontal** boxes. Obtain the images and annotations under the respective dataset terms.

| Dataset | CLI name | Classes | Train / val / evaluation images | Evaluation split |
|---|---|---:|---|---|
| [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) | visdrone | 10 | 6,471 / 548 / 1,610 | test-dev as `test` |
| [AI-TOD](https://github.com/jwwangchn/AI-TOD) | aitod | 8 | 11,214 / 2,804 / 14,018 | test |
| [CODrone](https://github.com/AHideoKuzeA/CODrone-A-Comprehensive-Oriented-Object-Detection-benchmark-for-UAV) | codrone | 12 | 5,002 / 2,000 / 2,000 | val, reused for selection |

Under each `--root` place files in `images/{train,val,test}/` and matching `labels/{train,val,test}/` directories. CODrone needs train and val only. Use flat directories, unique image stems, JPEG or PNG and one same-stem UTF-8 text file per image. Background images need an empty annotation file. Each label row contains `class_id center_x center_y width height` normalized by original image dimensions, with zero-based IDs in this order:

```text
visdrone  pedestrian people bicycle car van truck tricycle awning-tricycle bus motor
aitod     airplane bridge storage-tank ship swimming-pool vehicle person wind-mill
codrone   car truck traffic-sign people motor bicycle traffic-light tricycle bridge bus boat ship
```

For VisDrone, exclude ignored regions and category 11, keep valid categories 1–10 and subtract one. For other sources map by category name. For a pixel box (x, y, w, h) with top-left origin and image size W × H use ((x+w/2)/W, (y+h/2)/H, w/W, h/H). Use the official horizontal annotations for CODrone. This evaluation uses COCO-style metrics on converted labels. It does not implement a separate challenge-server ignore-region protocol.

## 4. Train and evaluate

The following commands train the baseline and full detector independently for each seed. Change `DATA` and `ROOT` together for AI-TOD or CODrone. The output directory must be new. Allow write access to dataset label caches.

```bash
set -e
DATA=visdrone
ROOT="$PWD/datasets/VisDrone2019"
for model in baseline full; do
  for seed in 0 1 2; do
    run="runs/$DATA/$model/seed$seed"
    python train.py --dataset "$DATA" --root "$ROOT" --variant "$model" --seed "$seed" --device 0 --output "$run"
    python evaluate.py --dataset "$DATA" --root "$ROOT" --weights "$run/fit/weights/best.pt" --device 0 --output "$run/eval"
  done
  python summarize.py runs/"$DATA"/"$model"/seed{0,1,2}/eval/metrics.json
done
```

- Single GPU, FP32, 640 × 640, 300 epochs, batch 4, four workers, no early stopping. AdamW uses initial LR 0.0001, linear final factor 0.7, weight decay 0.0001 and nominal batch 4. The bundled trainer interprets `warmup_epochs` as **iterations**. The launcher passes 2,000.
- Mosaic and MixUp probabilities are 0.5 each. Disable both for the final 30 epochs of a 300-epoch run. See `train.py` for all explicit overrides. Save `protocol.yaml`, `fit/args.yaml`, the commit ID and local package versions for each run. The launcher builds the selected variant in memory. Use `protocol.yaml` for the variant identity and `sfe_variants.py` for block substitutions.
- Best checkpoint selection uses validation fitness (0.1 × AP50 + 0.9 × AP) and EMA weights. For CODrone this is a validation result, not an independent held-out test. Report the final metrics from `eval/metrics.json`. The RT-DETR validator exports the top class per query for 300 queries without NMS. Evaluation uses original-resolution boxes, COCO area ranges, IoU 0.50 to 0.95 by 0.05, 101 recall levels and maxDets 300. Undefined size metrics are null.
- `summarize.py` checks seeds and protocol fields, then computes arithmetic means and sample SDs from unrounded scores in percent. Only the displayed summary is rounded. Hardware, libraries, initialization and conversion choices can affect results.

## 5. Reproduce the ablations

Use the same loop with the desired variant names. Train each distinct configuration separately. The class count overrides the template value of 80.

| Comparison | `--variant` names in row order |
|---|---|
| Components | `baseline rxfa csp gc rxfa-csp rxfa-gc csp-gc full` |
| Decoder | `rxfa-csp` (no relation bias), `rs-ra iou giou gwd kld full` |
| Frequency processing, VisDrone | `s5-a s5-b s5-c s5-d` |
| Matched widths, VisDrone | `s6-a s6-b s6-c s6-d` |

S5 A uses a direct channel product and spatial multiplication. B uses FFT without an additional weight. C permutes the selected bins with fixed seed 4759643 while preserving conjugate pairs. D selects radial frequencies above 0.3 cycles per sample. S6 pairs A/B at 64/128/256/512 and C/D at 128/256/384/384. S5 D, S6 A and S6 D correspond to full, baseline and RXFA only. Reuse the same runs for identical configurations.

For decoder sensitivity, keep the full checkpoint fixed. Run the unmodified evaluation above and halve one input group at a time. For example:

```bash
for group in spatial angle similarity; do
  python evaluate.py --dataset visdrone --root datasets/VisDrone2019 \
    --weights runs/visdrone/full/seed0/fit/weights/best.pt --halve "$group" \
    --output "runs/visdrone/full/seed0/half-$group" --device 0
done
```

Repeat for the other seeds. The perturbation is applied before the shared relation MLP at both transitions. The decoder variants above cover the listed encodings. An RS-only training variant and external detector training pipelines are outside this release.

## 6. Inference, complexity and timing

```bash
W=runs/visdrone/full/seed0/fit/weights/best.pt
python detect.py --weights "$W" --source datasets/VisDrone2019/images/test --conf 0.25 --device 0 --output runs/visdrone-pred
python profile_table5_complexity.py --nc 10 --imgsz 640
python profile_table7_params.py --nc 10
for b in 1 4; do
  python benchmark.py --weights "$W" --batch "$b" --device cuda:0 --warmup 100 --runs 1000
done
```

The two profile scripts need no weights. THOP counts a MAC as two FLOPs. Custom tensor operations may be omitted. Profile counts refer to unfused networks. The timing script uses a fused FP32 model, a pre-resized CPU uint8 tensor, device transfer, normalization, forward pass and box/score extraction. It synchronizes each iteration and excludes disk I/O, decoding, resizing and rendering. It prints batch latency and throughput separately. This measures detector latency, not a per-module breakdown.

## Implementation

- `ultralytics/nn/extra_modules/block.py` implements RXFA (`C2f_RCB`), SPDConv and CSP-ECK (`CSPOmniKernel`, `OmniKernel` and `FGM`).
- `ultralytics/nn/modules/head.py` and `transformer.py` implement GCDecoder and position relations.
- `ultralytics/nn/tasks.py` connects modules to the YAML parser.

This implementation builds on RT-DETR and the Ultralytics AGPL-3.0 codebase. Retain the source notices and follow applicable upstream and dataset licenses.
