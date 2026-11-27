"""Integrity and loader failure checks use local synthetic byte fixtures."""

import pytest

from diabetes_ai import provenance
from diabetes_ai.provenance import ArtifactError, artifact_record, checked_artifact, write_immutable


def test_immutable_artifact_cannot_be_replaced(tmp_path):
    path = tmp_path / "fixture.raw"
    write_immutable(path, b"original fixture")
    write_immutable(path, b"original fixture")
    with pytest.raises(ArtifactError, match="overwrite immutable"):
        write_immutable(path, b"changed fixture")
    assert path.read_bytes() == b"original fixture"


def test_tampering_detected_before_reading(tmp_path):
    path = tmp_path / "fixture.csv"
    path.write_bytes(b"original fixture")
    record = artifact_record(path, tmp_path)
    assert checked_artifact(record, tmp_path) == path.resolve()
    path.write_bytes(b"changed fixture")
    with pytest.raises(ArtifactError, match="hash mismatch"):
        checked_artifact(record, tmp_path)


def test_paths_cannot_escape_artifact_root(tmp_path):
    with pytest.raises(ArtifactError, match="escapes"):
        checked_artifact({"path": "../outside.csv", "sha256": "0" * 64}, tmp_path)


def test_blocked_source_never_falls_back_to_fixture(tmp_path, monkeypatch):
    def blocked(url):
        raise ArtifactError(f"Source access failed: {url}; retry python -m diabetes_ai audit")
    monkeypatch.setattr(provenance, "_download", blocked)
    with pytest.raises(ArtifactError, match="retry python"):
        provenance.acquire_uci(tmp_path)
    assert not (tmp_path / "source_manifest.json").exists()


def test_existing_unproven_file_not_silently_adopted(tmp_path, monkeypatch):
    path = tmp_path / "uci891_data.csv"
    path.write_bytes(b"unproven synthetic fixture")
    metadata = {"status": 200, "data": {"uci_id": 891, "data_url": "https://archive.ics.uci.edu/static/public/891/data.csv"}}
    def fixture_download(url):
        content = provenance.json_bytes(metadata) if url == provenance.UCI_API else b"different downloaded fixture"
        return content, url
    monkeypatch.setattr(provenance, "_download", fixture_download)
    with pytest.raises(ArtifactError, match="immutable"):
        provenance.acquire_uci(tmp_path)
    assert path.read_bytes() == b"unproven synthetic fixture"
