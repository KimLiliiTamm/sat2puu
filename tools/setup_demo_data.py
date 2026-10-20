#!/usr/bin/env python3
"""Verify or install the small, versioned demo data bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile


MAX_BYTES = 300 * 1024 * 1024
MAX_FILES = 1000
MODEL_SUFFIXES = {
    ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".joblib", ".onnx",
    ".h5", ".hdf5", ".keras", ".safetensors", ".bin", ".model", ".ubj",
}
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SetupError(Exception):
    """A validation or installation failure safe to show without a traceback."""


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def safe_path(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise SetupError(f"Invalid bundle path: {value!r}")
    if any(ord(char) < 32 for char in value):
        raise SetupError(f"Control character in bundle path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/")):
        raise SetupError(f"Unsafe bundle path: {value!r}")
    if ":" in value or str(path) != value:
        raise SetupError(f"Nonportable bundle path: {value!r}")
    if any(part.casefold() in {"models", "weights", "checkpoints", ".git", ".cache"}
           for part in path.parts):
        raise SetupError(f"Forbidden bundle directory: {value}")
    if path.suffix.casefold() in MODEL_SUFFIXES:
        raise SetupError(f"Model files are not demo data: {value}")
    return value


def sha256_value(value: object, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise SetupError(f"Manifest needs a valid SHA-256 for {label}.")
    return value.lower()


def read_manifest() -> tuple[dict, dict[str, dict]]:
    path = PROJECT_ROOT / "docs" / "demo_data.json"
    try:
        if path.stat().st_size > 1024 * 1024:
            raise SetupError("Demo data manifest exceeds 1 MiB.")
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SetupError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise SetupError("Demo data manifest must be a JSON object.")
    config["sha256"] = sha256_value(config.get("sha256"), "archive")
    rows = config.get("members", config.get("expected_members"))
    if not isinstance(rows, list) or not 0 < len(rows) <= MAX_FILES:
        raise SetupError(f"Manifest must list 1–{MAX_FILES} members.")
    members = {}
    spellings = {}
    total = 0
    for row in rows:
        if not isinstance(row, dict):
            raise SetupError("Each manifest member must be an object.")
        name = safe_path(row.get("path"))
        if name in members:
            raise SetupError(f"Duplicate manifest member: {name}")
        size = row.get("bytes")
        if type(size) is not int or size < 0:
            raise SetupError(f"Invalid byte count for {name}")
        total += size
        for prefix in [str(parent) for parent in PurePosixPath(name).parents
                       if str(parent) != "."] + [name]:
            key = prefix.casefold()
            if key in spellings and spellings[key] != prefix:
                raise SetupError(f"Case-colliding manifest path: {prefix}")
            spellings[key] = prefix
        members[name] = {"bytes": size, "sha256": sha256_value(row.get("sha256"), name)}
    if total > MAX_BYTES:
        raise SetupError("Manifest exceeds the 300 MiB uncompressed limit.")
    for name in members:
        if any(str(parent) in members for parent in PurePosixPath(name).parents):
            raise SetupError(f"File/directory collision in manifest: {name}")
    return config, members


def ensure_directory(path: Path, created: list[Path] | None = None) -> None:
    """Create a directory without following symlinks in its ancestry."""
    if path == path.parent:
        return
    ensure_directory(path.parent, created)
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        try:
            path.mkdir()
            if created is not None:
                created.append(path)
        except FileExistsError:
            pass
        mode = path.lstat().st_mode
    if not stat.S_ISDIR(mode) or stat.S_ISLNK(mode):
        raise SetupError(f"Expected a real directory, found a file or symlink: {path}")


def inspect_destination(root: Path, members: dict[str, dict]) -> tuple[list[str], list[str]]:
    missing, conflicts = [], []
    for name, expected in members.items():
        target = root / name
        blocked = False
        parents = [root] + [root / parent for parent in reversed(target.relative_to(root).parents)
                            if str(parent) != "."]
        for candidate in parents:
            try:
                mode = candidate.lstat().st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
                conflicts.append(str(candidate))
                blocked = True
                break
        if blocked:
            continue
        try:
            mode = target.lstat().st_mode
        except FileNotFoundError:
            missing.append(name)
            continue
        if (not stat.S_ISREG(mode) or stat.S_ISLNK(mode)
                or target.stat().st_size != expected["bytes"]
                or digest(target) != expected["sha256"]):
            conflicts.append(name)
    return missing, sorted(set(conflicts))


def refuse_conflicts(conflicts: list[str]) -> None:
    if conflicts:
        examples = "\n  ".join(conflicts[:8])
        raise SetupError(
            "Existing files do not match this demo bundle:\n  " + examples
            + "\nNo files were overwritten. Choose a clean external --root, or use your existing dataset."
        )


def checked_archive(archive: Path, config: dict) -> Path:
    if not archive.is_file() or archive.is_symlink():
        raise SetupError(f"Archive must be a regular local file: {archive}")
    if archive.stat().st_size > MAX_BYTES:
        raise SetupError("Archive exceeds the 300 MiB download limit.")
    if digest(archive) != config["sha256"]:
        raise SetupError(f"Archive SHA-256 mismatch: {archive}")
    return archive


def download(config: dict, cache: Path) -> Path:
    repository = config.get("repository", config.get("repo"))
    tag = config.get("tag", config.get("release"))
    asset = config.get("asset")
    if not isinstance(repository, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", repository):
        raise SetupError("Manifest needs repository in OWNER/REPO format.")
    if not isinstance(tag, str) or not tag or tag.startswith("-"):
        raise SetupError("Manifest needs a release tag.")
    if (not isinstance(asset, str) or not asset.endswith(".zip")
            or Path(asset).name != asset or any(char in asset for char in "\\*?[]")):
        raise SetupError("Manifest needs an exact ZIP asset filename.")
    ensure_directory(cache)
    cached = cache / (config["sha256"] + ".zip")
    if cached.exists():
        return checked_archive(cached, config)
    if not shutil.which("gh"):
        raise SetupError("Install GitHub CLI and run 'gh auth login', or use --archive PATH.")
    with tempfile.TemporaryDirectory(prefix="download-", dir=cache) as temporary:
        directory = Path(temporary)
        result = subprocess.run(
            ["gh", "release", "download", tag, "--repo", repository,
             "--pattern", asset, "--dir", str(directory)], check=False,
        )
        if result.returncode:
            raise SetupError("GitHub download failed. Check 'gh auth status' and private repository access.")
        source = checked_archive(directory / asset, config)
        # Hard linking publishes a complete verified download without replacing a cache entry.
        try:
            os.link(source, cached)
        except FileExistsError:
            checked_archive(cached, config)
    return cached


def extract_checked(archive: Path, staging: Path, members: dict[str, dict]) -> None:
    with zipfile.ZipFile(archive) as bundle:
        infos = bundle.infolist()
        if len(infos) > MAX_FILES:
            raise SetupError(f"Archive exceeds {MAX_FILES} ZIP entries.")
        found = {}
        total = 0
        for info in infos:
            raw = info.filename[:-1] if info.is_dir() else info.filename
            name = safe_path(raw)
            if name in found:
                raise SetupError(f"Duplicate ZIP member: {name}")
            found[name] = info
            mode = info.external_attr >> 16
            kind = stat.S_IFMT(mode)
            if stat.S_ISLNK(mode) or kind not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise SetupError(f"ZIP member is not a regular file/directory: {name}")
            if info.flag_bits & 1:
                raise SetupError(f"Encrypted ZIP member: {name}")
            if info.is_dir():
                if kind not in (0, stat.S_IFDIR):
                    raise SetupError(f"Invalid ZIP directory: {name}")
                continue
            if kind == stat.S_IFDIR or name not in members:
                raise SetupError(f"Unexpected ZIP file: {name}")
            if info.file_size != members[name]["bytes"]:
                raise SetupError(f"ZIP byte count mismatch: {name}")
            total += info.file_size
            if total > MAX_BYTES:
                raise SetupError("Archive exceeds the 300 MiB uncompressed limit.")
        files = {name for name, info in found.items() if not info.is_dir()}
        if files != set(members):
            raise SetupError("ZIP members do not match the manifest.")
        allowed_dirs = {str(parent) for name in members for parent in PurePosixPath(name).parents}
        if any(info.is_dir() and name not in allowed_dirs for name, info in found.items()):
            raise SetupError("ZIP contains an unexpected directory.")
        for name in sorted(members):
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            value = hashlib.sha256()
            count = 0
            with bundle.open(found[name]) as source, target.open("xb") as destination:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    count += len(block)
                    if count > members[name]["bytes"]:
                        raise SetupError(f"Expanded ZIP member exceeds its limit: {name}")
                    value.update(block)
                    destination.write(block)
            if count != members[name]["bytes"] or value.hexdigest() != members[name]["sha256"]:
                raise SetupError(f"Extracted member integrity mismatch: {name}")


def install(archive: Path, root: Path, cache: Path, members: dict[str, dict]) -> None:
    ensure_directory(cache)
    with tempfile.TemporaryDirectory(prefix="extract-", dir=cache) as temporary:
        staging = Path(temporary)
        extract_checked(archive, staging, members)
        missing, conflicts = inspect_destination(root, members)
        refuse_conflicts(conflicts)
        installed, created_dirs = [], []
        try:
            for name in missing:
                target = root / name
                ensure_directory(target.parent, created_dirs)
                # Atomic, no-clobber installation on the same filesystem.
                os.link(staging / name, target)
                installed.append(target)
            remaining, conflicts = inspect_destination(root, members)
            refuse_conflicts(conflicts)
            if remaining:
                raise SetupError("Installation verification found missing files.")
        except BaseException:
            for path in reversed(installed):
                path.unlink()
            for path in reversed(created_dirs):
                try:
                    path.rmdir()
                except OSError:
                    pass
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true", help="download the private release using authenticated gh")
    mode.add_argument("--archive", type=Path, help="install from an existing ZIP")
    mode.add_argument("--check", "--status", action="store_true", help="verify installed demo files (default)")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="data destination (default: project directory)")
    args = parser.parse_args()
    try:
        config, members = read_manifest()
        # Resolve the selected root once; all descendants must be real directories/files.
        root = args.root.expanduser().resolve()
        missing, conflicts = inspect_destination(root, members)
        refuse_conflicts(conflicts)
        if not missing:
            print(f"Verified {len(members)} demo files in {root}; reusing existing data.")
            return 0
        if not args.download and args.archive is None:
            raise SetupError(f"Missing {len(missing)} demo files in {root}. Use --download or --archive PATH.")
        ensure_directory(root)
        cache = root / ".cache" / "demo-data"
        archive = download(config, cache) if args.download else checked_archive(args.archive.expanduser(), config)
        install(archive, root, cache, members)
        print(f"Verified and installed {len(missing)} demo files in {root}.")
        return 0
    except (SetupError, OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
        print(f"Demo data setup failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
