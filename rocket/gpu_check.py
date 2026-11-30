#!/usr/bin/env python3
"""Check that torch sees the GPU, that the model runs on it, and how fast a worst-case step is.

1. Prints Python, torch, CUDA and GPU information.
2. Runs the model's own synthetic smoke test (CPU, from sat2puu/model.py).
3. Runs the same model on the GPU and compares it with the CPU result.
4. Times forward + backward + AdamW steps on a synthetic worst-case batch
   (128 stands x 128 cells x 48 dates x 18 channels) for each --hidden width and records
   peak GPU memory. Synthetic numbers only; real speed comes from the training test.

    .venv/bin/python rocket/gpu_check.py --out /path/to/runs/<date>_gpu_check/gpu_check.json
"""
from __future__ import annotations

import argparse
import json
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sat2puu.model import OpticalCompositionModel, multitask_loss, smoke, targets_from_composition  # noqa: E402


def synthetic_batch(stands, cells, dates, device, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(stands, cells, dates, 18, generator=generator)
    mask = torch.rand(stands, cells, dates, generator=generator) > 0.4
    doy = torch.linspace(75, 310, dates).expand(stands, -1).clone()
    y = torch.rand(stands, 7, generator=generator)
    y = y / y.sum(1, keepdim=True)
    return x.to(device), mask.to(device), doy.to(device), y.to(device)


def time_steps(hidden, device, stands, cells, dates, warmup, steps):
    torch.manual_seed(0)
    model = OpticalCompositionModel("optical_mean", np.full(7, 1 / 7), hidden=hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    x, mask, doy, y = synthetic_batch(stands, cells, dates, device)
    dominant, purity = targets_from_composition(y)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    durations = []
    for step in range(warmup + steps):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        prediction, aux = model(x, mask, doy, return_aux=True)
        loss, _ = multitask_loss(prediction, aux, y, dominant, purity)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if step >= warmup:
            durations.append(time.perf_counter() - started)
    milliseconds = 1000 * float(np.median(durations))
    return {"hidden": hidden, "parameters": model.parameter_counts()["supervised"],
            "batch": [stands, cells, dates, 18], "median_step_ms": milliseconds,
            "compute_only_minutes_per_2300_step_epoch": milliseconds * 2300 / 60000,
            "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None,
            "loss_finite": bool(torch.isfinite(loss).all())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda", help="cuda (default) or cpu for a quick local test")
    parser.add_argument("--hidden", default="48,96")
    parser.add_argument("--stands", type=int, default=128)
    parser.add_argument("--cells", type=int, default=128)
    parser.add_argument("--dates", type=int, default=48)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out", help="write the JSON report here (a new file)")
    args = parser.parse_args(argv)

    report = {"host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
              "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    print(json.dumps(report, indent=2), flush=True)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            print("CUDA NOT AVAILABLE: torch cannot see a GPU. Stop here and check nvidia-smi / the driver.", flush=True)
            return 1
        report.update({"gpu": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
                       "torch_arch_list": torch.cuda.get_arch_list(), "device_count": torch.cuda.device_count()})
    device = torch.device(args.device)

    smoke_report = smoke()
    report["model_smoke_cpu"] = smoke_report["status"]
    print(f"Model smoke test on CPU: {smoke_report['status']}", flush=True)

    torch.manual_seed(1)
    model = OpticalCompositionModel("optical_mean", np.full(7, 1 / 7)).eval()
    x, mask, doy, _ = synthetic_batch(8, 32, 20, torch.device("cpu"), seed=3)
    with torch.inference_mode():
        cpu_out = model(x, mask, doy)
        device_out = model.to(device)(x.to(device), mask.to(device), doy.to(device)).cpu()
    difference = float((cpu_out - device_out).abs().max())
    report["cpu_vs_device_max_abs_difference"] = difference
    report["cpu_vs_device_close"] = difference < 1e-4
    print(f"Same model on {device} vs CPU: max difference {difference:.2e} ({'OK' if difference < 1e-4 else 'TOO LARGE'})", flush=True)

    report["timing"] = []
    for hidden in (int(h) for h in args.hidden.split(",")):
        result = time_steps(hidden, device, args.stands, args.cells, args.dates, args.warmup, args.steps)
        report["timing"].append(result)
        print(f"hidden {hidden}: {result['median_step_ms']:.1f} ms per step, peak GPU "
              f"{result['peak_gpu_gib'] if result['peak_gpu_gib'] is None else round(result['peak_gpu_gib'], 2)} GiB, "
              f"~{result['compute_only_minutes_per_2300_step_epoch']:.1f} min compute per 2300-step epoch", flush=True)
    report["passed"] = bool(report["cpu_vs_device_close"] and all(r["loss_finite"] for r in report["timing"]))
    print(f"\nGPU CHECK {'PASSED' if report['passed'] else 'FAILED'}", flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, default=str)
        print(f"Report written to {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
