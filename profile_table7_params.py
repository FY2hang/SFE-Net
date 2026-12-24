"""Profile parameter counts for the four CSP-ECK channel allocations in Table 7.

The surrounding SFE-Net configuration is fixed to the complete Table 5 model:
RXFA backbone, four RepC3 neck blocks, CSP-ECK, and GCDecoder.  Only the
``alpha`` and ``beta`` channel fractions of CSPOmniKernel are changed.
"""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from ultralytics.nn import tasks
from ultralytics.nn.tasks import RTDETRDetectionModel

from profile_table5_complexity import load_yaml, with_decoder, with_repc3_neck


ROOT = Path(__file__).resolve().parent
CONFIGURATIONS = ((0.25, 0.0), (0.25, 0.25), (0.5, 0.5), (0.75, 0.25))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nc", type=int, default=10)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmark_results/table7_csp_eck_params_nc10.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = "rtdetr-C2f-RCB-SOEP-repc3.yaml"
    config = with_decoder(with_repc3_neck(load_yaml(source)), enabled=True)

    csp_class = tasks.CSPOmniKernel
    original_init = csp_class.__init__
    results = []

    try:
        for alpha, beta in CONFIGURATIONS:
            def fixed_init(self, dim, *unused_args, _alpha=alpha, _beta=beta, **unused_kwargs):
                original_init(self, dim, alpha=_alpha, beta=_beta)

            csp_class.__init__ = fixed_init
            model = RTDETRDetectionModel(copy.deepcopy(config), nc=args.nc, verbose=False).eval()
            csp_modules = [module for module in model.modules() if isinstance(module, csp_class)]
            if len(csp_modules) != 1:
                raise RuntimeError(
                    f"Expected one CSPOmniKernel module, found {len(csp_modules)}"
                )

            params = sum(parameter.numel() for parameter in model.parameters())
            csp_params = sum(parameter.numel() for parameter in csp_modules[0].parameters())
            result = {
                "alpha": alpha,
                "beta": beta,
                "residual_fraction": 1.0 - alpha - beta,
                "params": params,
                "params_m": params / 1e6,
                "params_m_rounded_2dp": round(params / 1e6, 2),
                "csp_eck_module_params": csp_params,
            }
            results.append(result)
            print(
                f"alpha={alpha:.2f}, beta={beta:.2f}: "
                f"{params:,} parameters ({params / 1e6:.6f} M)"
            )
            del model
    finally:
        csp_class.__init__ = original_init

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "classes": args.nc,
            "source_config": source,
            "fixed_components": ["RXFA", "four RepC3 neck blocks", "GCDecoder"],
            "varied_component": "CSPOmniKernel alpha and beta only",
            "metric": "total number of model parameters",
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
