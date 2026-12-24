"""Evaluate horizontal YOLO annotations with COCO AP and AR at 300 detections."""
import argparse
import json
import math
from pathlib import Path

from PIL import Image

from train import CLASSES, data_yaml
from ultralytics import RTDETR
from ultralytics.nn.modules.transformer import GaussianCombinedPositionRelationEmbedding

HALVE = {"spatial": slice(0, 4), "similarity": slice(4, 5), "angle": slice(5, 6)}


def ground_truth(root, split, names, output):
    images, annotations, ids = [], [], set()
    for path in sorted((root / "images" / split).iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        if path.stem in ids:
            raise ValueError(f"Repeated image stem: {path.stem}")
        ids.add(path.stem)
        with Image.open(path) as image:
            w, h = image.size
        images.append(dict(id=path.stem, file_name=path.name, width=w, height=h))
        label = root / "labels" / split / (path.stem + ".txt")
        # Require an explicit empty file for background images.
        for line in label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls, x, y, bw, bh = map(float, line.split())
            if not (cls.is_integer() and 0 <= cls < len(names) and
                    0 <= x <= 1 and 0 <= y <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                raise ValueError(f"Invalid YOLO box in {label}: {line}")
            box = [(x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h]
            annotations.append(dict(id=len(annotations) + 1, image_id=path.stem, category_id=int(cls),
                                    bbox=box, area=box[2] * box[3], iscrowd=0))
    if not annotations:
        raise ValueError("No ground truth found. Check the split and horizontal label files.")
    categories = [dict(id=i, name=name) for i, name in enumerate(names)]
    output.write_text(json.dumps(dict(info={}, images=images, annotations=annotations, categories=categories)))
    return ids


def evaluate_predictions(ground_truth: Path, predictions: Path, max_dets: int) -> dict[str, float | int | str]:
    """Evaluate predictions and return the manuscript detection metrics."""
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_ground_truth = COCO(str(ground_truth))
    coco_predictions = coco_ground_truth.loadRes(str(predictions))
    evaluator = COCOeval(coco_ground_truth, coco_predictions, 'bbox')
    evaluator.params.maxDets = [1, 10, max_dets]
    evaluator.evaluate()
    evaluator.accumulate()

    # COCOeval.summarize() hard-codes maxDets=100 for its first AP entry. Read
    # the accumulated tensors directly so AP and AR use the same explicit
    # max_dets value (300 for RT-DETR's 300 object queries).
    precision = evaluator.eval['precision']  # [IoU, recall, class, area, maxDets]
    recall = evaluator.eval['recall']  # [IoU, class, area, maxDets]

    def valid_mean(values: np.ndarray) -> float:
        values = values[values > -1]
        return float(values.mean()) if values.size else float('nan')

    ap = valid_mean(precision[:, :, :, 0, 2])
    iou50_index = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.50))[0])
    iou75_index = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.75))[0])
    ap50 = valid_mean(precision[iou50_index, :, :, 0, 2])
    ap75 = valid_mean(precision[iou75_index, :, :, 0, 2])
    ap_small = valid_mean(precision[:, :, :, 1, 2])
    ap_medium = valid_mean(precision[:, :, :, 2, 2])
    ap_large = valid_mean(precision[:, :, :, 3, 2])
    average_recall = valid_mean(recall[:, :, 0, 2])
    ar1 = valid_mean(recall[:, :, 0, 0])
    ar10 = valid_mean(recall[:, :, 0, 1])
    ar_small = valid_mean(recall[:, :, 1, 2])
    ar_medium = valid_mean(recall[:, :, 2, 2])
    ar_large = valid_mean(recall[:, :, 3, 2])
    ar50 = valid_mean(recall[iou50_index, :, 0, 2])
    ar75 = valid_mean(recall[iou75_index, :, 0, 2])
    return {
        'AP': ap * 100.0,
        'AP50': ap50 * 100.0,
        'AP75': ap75 * 100.0,
        'APS': ap_small * 100.0,
        'APM': ap_medium * 100.0,
        'APL': ap_large * 100.0,
        'AR@1': ar1 * 100.0,
        'AR@10': ar10 * 100.0,
        f'AR@{max_dets}': average_recall * 100.0,
        'ARS': ar_small * 100.0,
        'ARM': ar_medium * 100.0,
        'ARL': ar_large * 100.0,
        'AR50': ar50 * 100.0,
        'AR75': ar75 * 100.0,
        'iou_thresholds': '0.50:0.05:0.95',
        'small_area_pixels_squared': '<= 32^2',
        'max_dets': max_dets,
    }


def sensitivity_hook(net, group):
    modules = [m for m in net.modules() if isinstance(m, GaussianCombinedPositionRelationEmbedding)]
    if len(modules) != 1 or modules[0].relation_metric != "gcd":
        raise ValueError("Use a full SFE-Net checkpoint for S7")

    def halve(module, args):
        x = args[0].clone()
        x[..., HALVE[group]] *= 0.5
        return (x,)

    return modules[0].proj.register_forward_pre_hook(halve)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", choices=CLASSES, default="visdrone")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--halve", choices=HALVE)
    args = parser.parse_args()
    split = "val" if args.dataset == "codrone" else "test"
    weights = args.weights.resolve(strict=True)
    model = RTDETR(str(weights))
    names = CLASSES[args.dataset].split()
    if list(model.names.values()) != names:
        raise ValueError(f"Checkpoint class order {model.names} does not match {names}")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    data = data_yaml(args.root, args.dataset, out / "dataset.yaml", split)
    gt = out / "ground_truth.json"
    ids = ground_truth(args.root, split, names, gt)
    hook = sensitivity_hook(model.model, args.halve) if args.halve else None
    try:
        model.val(data=data, split=split, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
                  device=args.device, max_det=300, conf=0.001, save_json=True, plots=False,
                  half=False, project=str(out), name="val", exist_ok=False)
    finally:
        if hook:
            hook.remove()
    pred = out / "val/predictions.json"
    if {p["image_id"] for p in json.loads(pred.read_text())} != ids:
        raise ValueError("Image IDs differ between predictions and ground truth")
    scores = evaluate_predictions(gt, pred, 300)
    result = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in scores.items()}
    result.update(dataset=args.dataset, split=split, images=len(ids), weights=str(weights),
                  halve=args.halve, imgsz=args.imgsz, variant=getattr(model.model, "sfe_variant", None),
                  seed=model.ckpt.get("train_args", {}).get("seed"))
    report = json.dumps(result, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
