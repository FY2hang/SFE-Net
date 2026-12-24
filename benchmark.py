"""Time the detector from an already resized uint8 CPU batch to model outputs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from ultralytics import RTDETR


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--runs", type=int, default=1000)
    args = p.parse_args()
    if args.runs < 1 or args.warmup < 0 or args.batch < 1:
        p.error("Invalid batch or iteration count")
    device = torch.device(args.device)
    net = RTDETR(str(args.weights.resolve(strict=True))).model.float().eval().to(device)
    net.fuse()
    x = torch.randint(256, (args.batch, 3, args.imgsz, args.imgsz),
                      dtype=torch.uint8, pin_memory=device.type == "cuda")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def step():
        pred = net(x.to(device).float().div_(255.0))[0]
        return pred[..., :4], pred[..., 4:].amax(dim=-1)

    for _ in range(args.warmup):
        step()
    elapsed = 0.0
    for _ in range(args.runs):
        sync()
        start = perf_counter()
        step()
        sync()
        elapsed += perf_counter() - start
    print(json.dumps(dict(device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                          torch=str(torch.__version__), batch=args.batch, size=args.imgsz,
                          warmup=args.warmup, runs=args.runs, ms_batch=1000 * elapsed / args.runs,
                          fps=args.batch * args.runs / elapsed)))


if __name__ == "__main__":
    main()
