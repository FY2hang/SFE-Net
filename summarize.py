"""Aggregate metrics from three distinct seeds under one evaluation protocol."""
import argparse
import json
import statistics
from pathlib import Path


def summarize(paths):
    rows = [json.loads(p.read_text()) for p in paths]
    if len(rows) != 3 or {r["seed"] for r in rows} != {0, 1, 2}:
        raise ValueError("Expected exactly one evaluation for each seed 0, 1 and 2")
    for key in ("dataset", "split", "images", "imgsz", "variant", "halve", "max_dets"):
        if len({r[key] for r in rows}) != 1:
            raise ValueError(f"Cannot combine different values of {key}")
    for key in ("AP", "AP50", "AP75", "APS", "APM", "APL", "AR@300"):
        v = [r[key] for r in rows]
        if None in v:
            print(f"{key}: n/a")
        else:
            print(f"{key}: {statistics.mean(v):.1f} ± {statistics.stdev(v):.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=3, type=Path)
    summarize(parser.parse_args().paths)
