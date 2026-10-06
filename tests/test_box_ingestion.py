import hashlib
import json

import pytest

from precompute.ingest_box_asset import ingest


def entry(data=b"reference bytes"):
    return {"box_file_id": "123", "box_version_id": "456",
            "size_bytes": len(data), "box_sha1": hashlib.sha1(data).hexdigest(),
            "filename": "reference.bin", "features": ["metadata"]}


def test_verified_copy_preserves_original_and_records_provenance(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"reference bytes")
    dest = tmp_path / "stage" / "reference.bin"
    result = ingest(source, dest, entry(), reserve_bytes=0)
    assert source.read_bytes() == dest.read_bytes() == b"reference bytes"
    assert result["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["box_version_id"] == "456"
    assert result["status"] == "verified_local_copy"


def test_corrupt_copy_never_publishes(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"different bytes")
    dest = tmp_path / "reference.bin"
    with pytest.raises(ValueError, match="size|checksum"):
        ingest(source, dest, entry(), reserve_bytes=0)
    assert not dest.exists()
    assert not list(tmp_path.glob("*.partial"))


def test_existing_different_destination_is_preserved(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"reference bytes")
    dest = tmp_path / "reference.bin"
    dest.write_bytes(b"existing research data")
    with pytest.raises(FileExistsError):
        ingest(source, dest, entry(), reserve_bytes=0)
    assert dest.read_bytes() == b"existing research data"


def test_existing_verified_destination_can_be_reused(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"reference bytes")
    result = ingest(source, source, entry(), reserve_bytes=0)
    assert result["status"] == "verified_existing_asset"


def test_disk_reserve_is_checked_before_copy(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"reference bytes")
    with pytest.raises(OSError, match="space"):
        ingest(source, tmp_path / "dest", entry(), reserve_bytes=10**30)
    assert not (tmp_path / "dest").exists()
