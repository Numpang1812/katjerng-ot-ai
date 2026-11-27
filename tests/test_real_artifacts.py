"""Optional real-data integrity checks; never fit models or inspect performance."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diabetes_ai.config import load_config
from diabetes_ai.data import make_partitions, stable_row_ids, validate_labels, validate_partitions
from diabetes_ai.provenance import acquire_uci, checked_artifact, sha256_file, verified_json
from diabetes_ai.schema import load_schema

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def real_split():
    path = ROOT / "data/processed/split_manifest.json"
    if not path.exists():
        pytest.skip("Real UCI audit/split unavailable; synthetic software checks do not satisfy research audit")
    manifest = verified_json(path)
    frame = pd.read_csv(checked_artifact(manifest["cleaned"], ROOT))
    return manifest, frame


def test_real_input_schema_and_modeling_exclusions(real_split):
    manifest, frame = real_split
    audited = verified_json(checked_artifact(manifest["audit_manifest"], ROOT))
    schema = load_schema(checked_artifact(manifest["questions"], ROOT))
    for key in ("raw", "metadata", "source_manifest", "cleaned", "questions"):
        checked_artifact(manifest[key], ROOT)
    source, metadata = acquire_uci(ROOT / "data/raw")  # Verified local cache; no network.
    assert metadata["data"]["uci_id"] == 891
    assert audited["source_kind"] == "real_uci_download"
    assert len(frame) == audited["findings"]["shape"][0]
    assert manifest["modeling_features"] == schema["question_sets"]["full"]
    assert not set(manifest["modeling_features"]) & set(schema["forbidden_feature_columns"])
    assert schema["metadata_sha256"] == source["files"]["metadata"]["sha256"]
    assert frame["row_id"].tolist() == stable_row_ids(manifest["raw"]["sha256"], len(frame))
    assert audited["findings"]["cleaning"]["class_counts_before"] == audited["findings"]["cleaning"]["class_counts_after"]


def test_real_saved_partitions_repeatable_and_complete(real_split):
    manifest, frame = real_split
    labels = validate_labels(frame[manifest["target"]].to_numpy())
    saved = {name: np.load(checked_artifact(record, ROOT), allow_pickle=False)
             for name, record in manifest["indices"].items()}
    groups = frame[manifest["grouping"]["respondent_id_column"]].to_numpy() if manifest["grouping"]["used"] else None
    validate_partitions(saved, len(frame), groups=groups)
    repeated = make_partitions(labels, seed=manifest["seed"], groups=groups)
    for name, positions in saved.items():
        np.testing.assert_array_equal(positions, repeated[name])
        assert len(positions) == manifest["partition_counts"][name]["rows"]
        for label in (0, 1):
            assert np.count_nonzero(labels[positions] == label) == manifest["partition_counts"][name]["class_counts"][str(label)]
    assert manifest["configuration_sha256"] == load_config(ROOT / "config/experiment.yaml").sha256
