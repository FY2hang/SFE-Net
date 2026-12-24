"""Profile the eight full-factorial Table 5 configurations.

All rows use four RepC3 neck blocks.  The only ablation factors are RXFA,
CSP-ECK, and GCDecoder.
"""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import yaml_load
from ultralytics.utils.torch_utils import thop


ROOT = Path(__file__).resolve().parent
CFG_DIR = ROOT / "ultralytics/cfg/models/rt-detr/rt-detr"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--nc", type=int, default=10)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmark_results/table5_complexity_all_repc3.json",
    )
    return parser.parse_args()


def load_yaml(name: str) -> dict:
    return yaml_load(CFG_DIR / name)


def with_decoder(config: dict, enabled: bool) -> dict:
    config = copy.deepcopy(config)
    decoder = config["head"][-1]
    decoder[2] = "GCDecoder" if enabled else "RTDETRDecoder"
    # Keep the common RT-DETR decoder arguments identical.  GCDecoder adds
    # only the relation-metric selector as its final argument.
    decoder[3] = ["nc", 256, 300, 4, 8, 3]
    if enabled:
        decoder[3].append("gcd")
    return config


def with_repc3_neck(config: dict) -> dict:
    """Return a copy whose four neck fusion blocks are RepC3 blocks."""
    config = copy.deepcopy(config)
    replaced = 0
    for layer in config["head"]:
        if layer[2] == "DGCST2":
            layer[1:] = [3, "RepC3", [256, 0.5]]
            replaced += 1
    repc3_count = sum(layer[2] == "RepC3" for layer in config["head"])
    if repc3_count != 4:
        raise RuntimeError(
            f"Expected four RepC3 neck blocks after conversion, found {repc3_count} "
            f"(converted {replaced} DGCST2 blocks)"
        )
    return config


def build_variants() -> list[tuple[str, bool, bool, bool, dict]]:
    topology = {
        (False, False): with_repc3_neck(load_yaml("rtdetr-r18.yaml")),
        (True, False): with_repc3_neck(load_yaml("rtdetr-C2f-RCB.yaml")),
        (False, True): with_repc3_neck(load_yaml("rtdetr-SOEP.yaml")),
        (True, True): with_repc3_neck(load_yaml("rtdetr-C2f-RCB-SOEP-repc3.yaml")),
    }
    rows = []
    for rxfa, csp, gcd, name in (
        (False, False, False, "Baseline"),
        (True, False, False, "RXFA"),
        (False, True, False, "CSP-ECK"),
        (False, False, True, "GCDecoder"),
        (True, True, False, "RXFA+CSP-ECK"),
        (True, False, True, "RXFA+GCDecoder"),
        (False, True, True, "CSP-ECK+GCDecoder"),
        (True, True, True, "RXFA+CSP-ECK+GCDecoder"),
    ):
        config = with_decoder(topology[(rxfa, csp)], gcd)
        dgcst2_count = sum(layer[2] == "DGCST2" for layer in config["head"])
        repc3_count = sum(layer[2] == "RepC3" for layer in config["head"])
        expected = (0, 4)
        if (dgcst2_count, repc3_count) != expected:
            raise RuntimeError(
                f"{name}: expected DGCST2/RepC3={expected}, found "
                f"DGCST2={dgcst2_count}, RepC3={repc3_count}"
            )
        rows.append((name, rxfa, csp, gcd, config))
    return rows


def profile_model(model: torch.nn.Module, imgsz: int) -> tuple[float, list[dict]]:
    """Return total GFLOPs and a THOP summary for each top-level model layer."""
    parameter = next(model.parameters())
    image = torch.empty((1, 3, imgsz, imgsz), device=parameter.device)
    macs, _, layer_info = thop.profile(
        copy.deepcopy(model),
        inputs=[image],
        verbose=False,
        ret_layer_info=True,
    )
    top_level = layer_info.get("model", (0.0, 0.0, {}))[2]
    layers = []
    for index, module in enumerate(model.model):
        layer_macs, layer_thop_params, _ = top_level.get(str(index), (0.0, 0.0, {}))
        layers.append(
            {
                "index": index,
                "from": module.f,
                "type": module.type,
                "actual_params": sum(p.numel() for p in module.parameters()),
                "thop_params": int(layer_thop_params),
                "macs": float(layer_macs),
                "flops": float(layer_macs) * 2,
            }
        )
    return float(macs) / 1e9 * 2, layers


def main() -> None:
    args = parse_args()
    results = []
    for name, rxfa, csp, gcd, config in build_variants():
        model = RTDETRDetectionModel(config, nc=args.nc, verbose=False).eval()
        params = sum(parameter.numel() for parameter in model.parameters())
        gflops, layer_profile = profile_model(model, imgsz=args.imgsz)
        results.append(
            {
                "configuration": name,
                "rxfa": rxfa,
                "csp_eck": csp,
                "gcdecoder": gcd,
                "gflops": gflops,
                "params": params,
                "params_m": params / 1e6,
                "backbone_stage_channels": (
                    {"S2": 128, "S3": 256, "S4": 384, "S5": 384}
                    if rxfa
                    else {"S2": 64, "S3": 128, "S4": 256, "S5": 512}
                ),
                "neck_output_channels": [256, 256, 256],
                "neck_blocks": ["RepC3", "RepC3", "RepC3", "RepC3"],
                "decoder": "GCDecoder" if gcd else "RTDETRDecoder",
                "resolved_config": config,
                "layer_profile": layer_profile,
            }
        )
        print(f"{name:27s} {gflops:8.3f} GFLOPs  {params / 1e6:8.5f} M")
        del model

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "input": [1, 3, args.imgsz, args.imgsz],
            "classes": args.nc,
            "flop_convention": "THOP profile; one MAC is counted as two FLOPs",
            "neck_policy": "All eight rows use four RepC3 neck blocks",
            "configuration_transform": (
                "Any DGCST2 neck block in a source YAML is replaced by RepC3 with "
                "repeats=3, output_channels=256, and expansion=0.5"
            ),
            "model_state": "PyTorch eval mode; randomly initialized weights are sufficient for static profiling",
            "measurement_boundary": (
                "raw model forward pass only; excludes image loading, decoding, resizing, normalization, "
                "host-to-device transfer, NMS, and other post-processing"
            ),
            "decoder_settings": {"queries": 300, "attention_heads": 8, "decoder_layers": 3},
        },
        "sources": {
            "baseline": str(CFG_DIR / "rtdetr-r18.yaml"),
            "rxfa": str(CFG_DIR / "rtdetr-C2f-RCB.yaml"),
            "csp_eck": str(CFG_DIR / "rtdetr-SOEP.yaml"),
            "full": str(CFG_DIR / "rtdetr-C2f-RCB-SOEP-repc3.yaml"),
        },
        "environment": {
            "python_torch": torch.__version__,
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
