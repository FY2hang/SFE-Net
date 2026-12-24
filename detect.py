"""Run SFE-Net on an image, a folder or a video."""
import argparse
from pathlib import Path

from ultralytics import RTDETR


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    model = RTDETR(str(args.weights.resolve(strict=True)))
    for _ in model.predict(source=str(args.source.resolve(strict=True)), device=args.device,
                           imgsz=args.imgsz, conf=args.conf, save=True, save_txt=True,
                           save_conf=True, project=str(out), name="predictions", stream=True):
        pass


if __name__ == "__main__":
    main()
