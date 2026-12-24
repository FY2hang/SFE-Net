"""Train SFE-Net or its controlled variants from local YOLO-format data."""
import argparse
from pathlib import Path

import torch
import yaml

from profile_table5_complexity import CFG_DIR, build_variants, load_yaml
from sfe_variants import S6, construct, verify
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import init_seeds

FULL = "rtdetr-C2f-RCB-SOEP-repc3.yaml"
CLASSES = {
    "visdrone": "pedestrian people bicycle car van truck tricycle awning-tricycle bus motor",
    "aitod": "airplane bridge storage-tank ship swimming-pool vehicle person wind-mill",
    "codrone": "car truck traffic-sign people motor bicycle traffic-light tricycle bridge bus boat ship",
}
T5 = ("baseline", "rxfa", "csp", "gc", "rxfa-csp", "rxfa-gc", "csp-gc", "full")
CONTROLS = {"s5-a": "no_fft", "s5-b": "plain_fft", "s5-c": "matched", "s5-d": "radial",
            **{"s6-" + k.lower(): v for k, v in S6.items()}}
RELATIONS = {"rs-ra": "none", "iou": "iou", "giou": "giou", "gwd": "gwd", "kld": "kld"}


def build_model(variant, nc):
    if variant in CONTROLS:
        if nc != 10:
            raise ValueError("S5/S6 controls require VisDrone (10 classes)")
        name = CONTROLS[variant]
        model = construct(name)
        verify(model, name)
    else:
        if variant == "full" or variant in RELATIONS:
            config = load_yaml(FULL)
            if variant in RELATIONS:
                config["head"][-1][3][-1] = RELATIONS[variant]
        else:
            config = build_variants()[T5.index(variant)][-1]
        model = RTDETRDetectionModel(config, nc=nc, verbose=False)
    model.sfe_variant = variant
    return model


def data_yaml(root, dataset, path, split="val"):
    root = root.expanduser().resolve()
    for part in {"train", "val", split}:
        for folder in ("images", "labels"):
            directory = root / folder / part
            if not directory.is_dir():
                raise FileNotFoundError(directory)
    params = dict(path=str(root), train="images/train", val="images/val",
                  test="images/test", names=CLASSES[dataset].split())
    path.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    return str(path)


def train(args):
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    data = data_yaml(args.root, args.dataset, dest / "dataset.yaml")
    options = dict(model=str(CFG_DIR / FULL), data=data, project=str(dest), name="fit",
                   device=args.device, workers=args.workers, imgsz=args.imgsz, batch=args.batch,
                   epochs=args.epochs, seed=args.seed, deterministic=True, pretrained=False,
                   amp=False, cache=False, optimizer="AdamW", lr0=1e-4, lrf=0.7, cos_lr=False,
                   weight_decay=1e-4, momentum=0.9, nbs=4, warmup_epochs=args.warmup_steps,
                   warmup_bias_lr=0.1, warmup_momentum=0.8, patience=0, save=True, plots=False,
                   mosaic=0.5, mixup=0.5, close_mosaic=30 if args.epochs > 30 else 0,
                   hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5, fliplr=0.5,
                   copy_paste=0.0, val=True, split="val")
    trainer = RTDETRTrainer(overrides=options.copy())
    init_seeds(args.seed, deterministic=True)
    trainer.model = build_model(args.variant, trainer.data["nc"])
    protocol = dict(variant=args.variant, dataset=args.dataset, options=options,
                    architecture=trainer.model.yaml, torch=str(torch.__version__))
    (dest / "protocol.yaml").write_text(yaml.safe_dump(protocol), encoding="utf-8")
    trainer.train()
    print("Selected checkpoint:", trainer.best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", choices=CLASSES, default="visdrone")
    parser.add_argument("--variant", choices=[*T5, *CONTROLS, *RELATIONS], default="full")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--device", default="0", help="One GPU index or cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    train(parser.parse_args())
