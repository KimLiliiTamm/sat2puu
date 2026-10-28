"""Run all Metsaregister WFS checks and write results/report.md and results/report.json.

Exit codes: 0 all ok (warnings allowed), 1 some check failed, 2 server unreachable.
"""

import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import requests

import checks
import wfs

HERE = Path(__file__).parent


def verdict(results: dict) -> list[str]:
    errors = [n for n, r in results.items() if r["status"] == "error"]
    warns = [n for n, r in results.items() if r["status"] == "warn"]
    fmt = results.get("formats", {}).get("formats", {})
    return [
        f"- Errors: {', '.join(errors) or 'none'}",
        f"- Warnings: {', '.join(warns) or 'none'}",
        f"- Missing layers: {', '.join(results.get('capabilities', {}).get('missing', [])) or 'none'}",
        f"- Formats: {', '.join(f'{k} {'ok' if v['ok'] else 'FAIL'}' for k, v in fmt.items()) or 'not checked'}",
    ]


def section(name: str, res: dict) -> list[str]:
    lines = [f"## {name}: {res['status'].upper()}", ""]
    for key, val in res.items():
        if key == "status":
            continue
        text = json.dumps(val, ensure_ascii=False, default=str)
        lines.append(f"- **{key}**: {text if len(text) <= 300 else text[:300] + ' ...'}")
    return lines + [""]


def write_report(results: dict, args: argparse.Namespace, out: Path, seconds: float) -> None:
    head = [
        "# Metsaregister WFS check", "",
        f"{datetime.now():%Y-%m-%d %H:%M}, {'quick' if args.quick else 'full'} run, bbox {args.bbox} (EPSG:3301), {seconds:.0f} s", "",
        "## Verdict", "", *verdict(results), "",
    ]
    body = [line for name, res in results.items() for line in section(name, res)]
    (out / "report.md").write_text("\n".join(head + body), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="skip big pulls, smaller bursts")
    parser.add_argument("--bbox", default="685000,6460000,695000,6470000", help="minx,miny,maxx,maxy in EPSG:3301")
    args = parser.parse_args()

    out = HERE / "results"
    (out / "samples").mkdir(parents=True, exist_ok=True)
    ctx = {"quick": args.quick, "bbox": [float(v) for v in args.bbox.split(",")], "results": out, "samples": out / "samples"}

    try:
        wfs.get({"request": "GetCapabilities"}, timeout=30).raise_for_status()
    except requests.RequestException as exc:
        print(f"Server unreachable: {exc}")
        return 2

    t0 = time.time()
    results: dict = {}
    for check in checks.ALL:
        try:
            results[check.__name__] = check(ctx)
        except Exception as exc:
            traceback.print_exc(limit=1)
            results[check.__name__] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            if check.__name__ == "schema":
                break
    write_report(results, args, out, time.time() - t0)
    print(f"Report: {out / 'report.md'}")
    return 1 if any(r["status"] == "error" for r in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
