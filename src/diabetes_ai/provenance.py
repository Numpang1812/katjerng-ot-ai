"""Immutable artifact IO and supported UCI source acquisition."""

import hashlib
import json
import importlib.metadata
import platform
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

UCI_API = "https://archive.ics.uci.edu/api/dataset?id=891"


class ArtifactError(RuntimeError):
    """Missing, conflicting, or unverifiable input/artifact."""


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def write_immutable(path: Path | str, content: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ArtifactError(f"Refusing to overwrite immutable artifact: {path}")
        return
    try:
        with path.open("xb") as handle:
            handle.write(content)
    except FileExistsError:
        if path.read_bytes() != content:
            raise ArtifactError(f"Conflicting artifact created concurrently: {path}")


def verified_json(path: Path | str) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Cannot read JSON artifact {path}: {error}") from error


def checked_artifact(record: dict, base: Path) -> Path:
    path = (base / record["path"]).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ArtifactError("Artifact path escapes its declared directory")
    if not path.is_file() or sha256_file(path) != record["sha256"]:
        raise ArtifactError(f"Artifact absent or hash mismatch: {path}")
    if "bytes" in record and path.stat().st_size != record["bytes"]:
        raise ArtifactError(f"Artifact byte count mismatch: {path}")
    return path


def artifact_record(path: Path | str, base: Path | None = None) -> dict:
    path = Path(path).resolve()
    base = (base or Path.cwd()).resolve()
    if not path.is_relative_to(base):
        raise ArtifactError(f"Artifact must stay inside project root: {path}")
    return {"path": path.relative_to(base).as_posix(), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def environment_versions() -> dict:
    from . import __version__
    return {"python": platform.python_version(), "diabetes_ai": __version__,
            "packages": {name: importlib.metadata.version(name) for name in
                          ("numpy", "pandas", "scikit-learn", "joblib", "PyYAML", "pytest")}}


def code_hash(paths) -> str:
    root = Path.cwd()
    records = {Path(path).relative_to(root).as_posix(): sha256_file(path) for path in paths}
    return hashlib.sha256(json_bytes(records)).hexdigest()


def run_directory(settings, kind="models") -> Path:
    import re

    name = settings["experiment_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ArtifactError("Experiment ID must be a single alphanumeric, hyphen/underscore path component")
    path = (Path(settings["paths"][kind]) / name).resolve()
    if not path.is_relative_to(Path.cwd()):
        raise ArtifactError("Experiment artifact directory escapes project root")
    return path


def _download(url: str) -> tuple[bytes, str]:
    try:
        with urlopen(Request(url, headers={"User-Agent": "ITM360-diabetes-ai/0.1"}), timeout=30) as response:
            content = response.read(80 * 1024 * 1024 + 1)
            if len(content) > 80 * 1024 * 1024:
                raise ArtifactError(f"Source exceeds 80 MiB download limit: {url}")
            return content, response.url
    except (HTTPError, URLError, OSError) as error:
        raise ArtifactError(
            f"Source access failed: {url}: {error}. "
            "Retry python -m diabetes_ai audit when source/network access is available."
        ) from error


def acquire_uci(raw_dir: Path | str) -> tuple[dict, dict]:
    """Fetch API metadata and its declared CSV, or verify an existing raw copy.

    The API endpoint is the one used by UCI's supported ucimlrepo client.
    Unproven raw files are never silently adopted or replaced.
    """
    raw_dir = Path(raw_dir)
    manifest_path = raw_dir / "source_manifest.json"
    if manifest_path.exists():
        manifest = verified_json(manifest_path)
        if manifest.get("dataset_id") != 891 or manifest.get("source_kind") != "uci_supported_api":
            raise ArtifactError("Raw source manifest must identify the supported UCI 891 source")
        for record in manifest["files"].values():
            checked_artifact(record, raw_dir)
        metadata = verified_json(checked_artifact(manifest["files"]["metadata"], raw_dir))
        _verify_metadata(metadata)
        if manifest["files"]["data"]["source_url"] != metadata["data"]["data_url"]:
            raise ArtifactError("CSV provenance URL differs from UCI metadata data_url")
        return manifest, metadata
    metadata_bytes, api_final = _download(UCI_API)
    try:
        metadata = json.loads(metadata_bytes)
    except ValueError as error:
        raise ArtifactError("UCI API response is not JSON") from error
    _verify_metadata(metadata)
    data_url = metadata["data"]["data_url"]
    csv_bytes, csv_final = _download(data_url)
    retrieved = datetime.now(timezone.utc).isoformat()
    records = {}
    for role, filename, content, source_url, final_url in (
        ("metadata", "uci891_metadata.json", metadata_bytes, UCI_API, api_final),
        ("data", "uci891_data.csv", csv_bytes, data_url, csv_final),
    ):
        write_immutable(raw_dir / filename, content)
        records[role] = {
            "path": filename, "source_url": source_url, "resolved_url": final_url,
            "retrieved_at_utc": retrieved, "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
        }
    manifest = {"manifest_version": "1.0.0", "dataset_id": 891,
                "source_kind": "uci_supported_api", "files": records}
    write_immutable(manifest_path, json_bytes(manifest))
    return manifest, metadata


def _verify_metadata(metadata):
    if not isinstance(metadata, dict) or metadata.get("status") != 200:
        raise ArtifactError("UCI API did not return a successful dataset response")
    data = metadata.get("data", {})
    if data.get("uci_id") != 891:
        raise ArtifactError("UCI metadata identifies a different dataset")
    url = data.get("data_url", "")
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "archive.ics.uci.edu" or "/891/" not in parsed.path:
        raise ArtifactError("UCI metadata did not declare an HTTPS UCI 891 CSV URL")
