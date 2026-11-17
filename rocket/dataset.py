"""Seal or verify a private sat2puu data package. Uses only the standard library."""

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path

SCHEMA = "sat2puu-data-package-v1"
ORDER = ["MA", "KS", "KU", "LV", "LM", "HB", "OTHER"]
ROLES = {"unassigned", "fit", "validation", "calibration", "test"}
MANIFEST = "manifest.json"
CHUNK = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def string_field(row, field):
    value = row.get(field)
    require(isinstance(value, str) and value.strip(), f"missing or empty {field}")
    return value


def digest(path):
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            hasher.update(chunk)
            size += len(chunk)
    require(size > 0, f"empty file {path.name}")
    return {"bytes": size, "sha256": hasher.hexdigest()}


def inventory(root):
    files = {}
    def fail(error):
        raise error

    for parent, directories, names in os.walk(root, onerror=fail):
        for name in directories + names:
            path = Path(parent) / name
            rel = path.relative_to(root)
            require(not path.is_symlink(), f"symlink in package: {rel}")
            if name in directories:
                require(rel.parts[0] in {"optical", "provenance"}, f"unexpected directory: {rel}")
                continue
            if str(rel) == MANIFEST:
                continue
            require(path.is_file(), f"expected a regular file: {rel}")
            require(str(rel) in {"contract.json", "roster.jsonl"}
                    or rel.parts[0] in {"optical", "provenance"}, f"unexpected file: {rel}")
            files[rel.as_posix()] = digest(path)
    require({"contract.json", "roster.jsonl"} <= files.keys(), "missing contract.json or roster.jsonl")
    return files


def validate_contract(contract):
    require(isinstance(contract, dict), "contract must be an object")
    for field in ("dataset_id", "registry_snapshot", "target_recipe", "grouping_recipe", "split_recipe"):
        string_field(contract, field)
    require(contract.get("species_order") == ORDER, "incorrect species_order")
    stage = string_field(contract, "stage")
    require(stage in {"registry", "optical"}, "invalid stage")
    if stage == "optical":
        string_field(contract, "optical_recipe")
    return stage


def check_row(row, stage, shards, db):
    require(isinstance(row, dict), "expected a row object")
    view, stand, geom, group = (string_field(row, f) for f in
                               ("view_id", "stand_id", "geometry_key", "group_id"))
    role = row.get("role")
    require(role in ROLES, "invalid role")
    db.execute("INSERT INTO views VALUES (?)", (view,))
    # Stable stand IDs bind repeat histories. Geometry keys bind physical duplicates
    # across different public IDs. Upstream lineage resolution can add further links.
    for kind, key, value in [("stand", stand, group), ("geometry", geom, group), ("role", group, role)]:
        previous = db.execute("SELECT value FROM links WHERE kind=? AND key=?", (kind, key)).fetchone()
        if previous is None:
            db.execute("INSERT INTO links VALUES (?, ?, ?)", (kind, key, value))
        else:
            require(previous[0] == value, f"inconsistent {kind} assignment")
    inventory_date = date.fromisoformat(string_field(row, "inventory_date"))
    require(date(2022, 1, 1) <= inventory_date <= date(2025, 12, 31), "outside 2022–25 inventory")
    area = row.get("area_ha")
    require(type(area) in {int, float} and math.isfinite(area) and area >= 0.25,
            "outside projected area contract")
    string_field(row, "growth_stage")
    status = row.get("target_status")
    require(status in {"usable", "missing", "quarantined", "out_of_scope"}, "invalid target_status")
    if status == "usable":
        shares = row.get("shares")
        require(isinstance(shares, list) and len(shares) == 7 and
                all(type(x) in {int, float} and 0 <= x <= 1 for x in shares) and
                math.isclose(sum(shares), 1.0, abs_tol=1e-6), "invalid composition shares")
    else:
        require(row.get("shares") is None, "unexpected shares for unavailable target")

    optical = row.get("optical_status")
    if stage == "registry":
        require(optical == "pending", "registry row must have pending optical status")
    else:
        require(optical in {"supported", "unsupported", "out_of_scope"}, "invalid optical_status")
    if optical == "supported":
        shard, index = row.get("optical_shard"), row.get("optical_row")
        require(shard in shards and type(index) is int and index >= 0, "invalid shard reference")
        db.execute("INSERT INTO locations VALUES (?, ?)", (shard, index))
    else:
        require(row.get("optical_shard") is None and row.get("optical_row") is None,
                "unexpected optical location")
    return role, status, optical


def inspect_package(root):
    files = inventory(root)
    contract = json.loads((root / "contract.json").read_bytes())
    stage = validate_contract(contract)
    shards = {name for name in files if name.startswith("optical/")}
    require((stage == "optical") == bool(shards), "stage and optical files disagree")
    counts = {name: Counter() for name in ("roles", "targets", "optical")}
    with tempfile.TemporaryDirectory() as scratch:
        db = sqlite3.connect(Path(scratch) / "roster.sqlite")
        try:
            db.executescript("""
                CREATE TABLE views (id TEXT PRIMARY KEY) WITHOUT ROWID;
                CREATE TABLE links (kind TEXT, key TEXT, value TEXT, PRIMARY KEY(kind, key)) WITHOUT ROWID;
                CREATE TABLE locations (shard TEXT, idx INTEGER, PRIMARY KEY(shard, idx)) WITHOUT ROWID;
            """)
            with (root / "roster.jsonl").open("rb") as stream:
                line_number = 0
                while line := stream.readline(CHUNK + 1):
                    line_number += 1
                    require(len(line) <= CHUNK, f"roster line {line_number} exceeds 1 MiB")
                    try:
                        values = check_row(json.loads(line), stage, shards, db)
                    except (ValueError, TypeError, sqlite3.IntegrityError, OverflowError) as exc:
                        raise ValueError(f"roster line {line_number}: {exc}") from exc
                    for counter, value in zip(counts.values(), values):
                        counter[value] += 1
            addressed = set()
            for name, n, last in db.execute("SELECT shard, count(*), max(idx) FROM locations GROUP BY shard"):
                require(last + 1 == n, "optical shard has noncontiguous indices")
                addressed.add(name)
            require(addressed == shards, "unreferenced optical shard")
        finally:
            db.close()
    return {"schema": SCHEMA, "dataset_id": contract["dataset_id"], "stage": stage,
            "views": line_number, "counts": counts, "files": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["seal", "verify"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expected-sha256", help="verify against a separately retained manifest digest")
    args = parser.parse_args()
    root = args.directory.resolve(strict=True)
    path = root / MANIFEST
    if args.operation == "seal":
        require(not args.expected_sha256, "--expected-sha256 applies to verify")
        require(not path.exists(), "release is already sealed")
        manifest = inspect_package(root)
        data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        with tempfile.NamedTemporaryFile(dir=root, prefix=".sealing-") as temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
            os.link(temp.name, path)  # Publish fully written bytes, refusing to replace a release.
    else:
        require(path.is_file() and not path.is_symlink(), "missing regular manifest.json")
        data = path.read_bytes()
        if args.expected_sha256:
            require(hashlib.sha256(data).hexdigest() == args.expected_sha256, "manifest digest mismatch")
        manifest = inspect_package(root)
        require(json.loads(data) == manifest, "package differs from sealed manifest")
    print(f"{args.operation}: {manifest['stage']} package, {manifest['views']} views, "
          f"manifest SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, sqlite3.Error) as error:
        sys.exit(str(error))
