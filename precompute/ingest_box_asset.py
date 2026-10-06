"""Verify and copy a locally downloaded Box asset without modifying its source.

Obtain the file using Box MCP (or an operator download when binary access is
disabled). Never pass an extracted representation as raw data unless both its
size and SHA-1 match Box. This module performs no network or server operations.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def digests(path: Path) -> dict:
    sha1, sha256 = hashlib.sha1(), hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            size += len(block)
            sha1.update(block)
            sha256.update(block)
    return {"size_bytes": size, "sha1": sha1.hexdigest(), "sha256": sha256.hexdigest()}


def verify(path: Path, asset: dict) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular local file, not a symlink")
    observed = digests(path)
    if observed["size_bytes"] != asset["size_bytes"]:
        raise ValueError("File size does not match the pinned Box version")
    if observed["sha1"] != asset["box_sha1"]:
        raise ValueError("File checksum does not match the pinned Box version")
    return observed


def ingest(source: Path, destination: Path, asset: dict,
           reserve_bytes: int = 2 * 1024**3) -> dict:
    """Fail closed on identity, disk-space, checksum or destination conflicts."""
    source, destination = Path(source), Path(destination)
    if not asset.get("box_file_id") or not asset.get("box_version_id"):
        raise ValueError("Pin the Box file ID and version ID before ingestion")
    if destination.is_symlink():
        raise FileExistsError("Destination is a symlink; no replacement allowed")
    if destination.exists():
        try:
            observed = verify(destination, asset)
        except ValueError as exc:
            raise FileExistsError("Existing destination differs; preserved unchanged") from exc
        status = "verified_existing_asset"
    else:
        verify(source, asset)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(destination.parent).free < asset["size_bytes"] + reserve_bytes:
            raise OSError("Insufficient disk space for asset and staging reserve")
        fd, temporary = tempfile.mkstemp(suffix=".partial", dir=destination.parent)
        staged = Path(temporary)
        try:
            with os.fdopen(fd, "wb") as target, source.open("rb") as original:
                shutil.copyfileobj(original, target, length=8 * 1024 * 1024)
                target.flush()
                os.fsync(target.fileno())
            observed = verify(staged, asset)
            # link is exclusive: a concurrent writer's destination is never replaced.
            os.link(staged, destination)
        finally:
            staged.unlink(missing_ok=True)
        status = "verified_local_copy"
    return {**asset, "local_destination": str(destination),
            "sha256": observed["sha256"], "status": status,
            "verified_utc": datetime.now(timezone.utc).isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("file_id")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    assets = json.loads(args.manifest.read_text())["assets"]
    matches = [a for a in assets if a["box_file_id"] == args.file_id]
    if len(matches) != 1:
        parser.error("Expected exactly one manifest entry for the Box file ID")
    result = ingest(args.source, args.destination, matches[0])
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    with args.receipt.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print("Verified", args.file_id, "version", result["box_version_id"])


if __name__ == "__main__":
    main()
