#!/usr/bin/env python3
"""Compare two training runs, e.g. an uninterrupted run and a killed-and-resumed one.

Prints whether the final model weights and the per-epoch validation metrics agree.

    .venv/bin/python rocket/compare_runs.py /path/to/runs/A /path/to/runs/B
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def epoch_metrics(run):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_epoch = {row["epoch"]: (row["validation"], row.get("validation_average"))
                for row in rows if row["type"] == "epoch"}  # last write wins
    return [by_epoch[e] for e in sorted(by_epoch)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--checkpoint", default="last.pt")
    args = parser.parse_args(argv)
    a_dir, b_dir = Path(args.first), Path(args.second)
    a = torch.load(a_dir / args.checkpoint, map_location="cpu", weights_only=False)
    b = torch.load(b_dir / args.checkpoint, map_location="cpu", weights_only=False)
    largest = max(float((a["model"][k].float() - b["model"][k].float()).abs().max()) for k in a["model"])
    identical = all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    print(f"{args.checkpoint}: {a_dir.name} at {a['progress']['epoch']}/{a['progress']['global_step']}, "
          f"{b_dir.name} at {b['progress']['epoch']}/{b['progress']['global_step']} (epoch/global step)")
    print(f"model weights identical: {identical}; largest difference {largest:.3g}")
    if "average" in a or "average" in b:  # runs with --ema-decay also keep averaged weights
        same_average = a.keys() >= {"average"} and b.keys() >= {"average"} \
            and all(torch.equal(a["average"][k], b["average"][k]) for k in a["average"])
        print(f"averaged weights identical: {same_average}")
        identical = identical and same_average
    ma, mb = epoch_metrics(a_dir), epoch_metrics(b_dir)
    same = ma == mb
    print(f"per-epoch validation metrics identical: {same} ({len(ma)} vs {len(mb)} epochs)")
    if not same:
        for epoch, (x, y) in enumerate(zip(ma, mb)):
            print(f"  epoch {epoch}: objective {x[0]['objective']:.6f} vs {y[0]['objective']:.6f}")
    return 0 if identical and same else 1


if __name__ == "__main__":
    sys.exit(main())
