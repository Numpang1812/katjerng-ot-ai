"""Exercise the freeze/evaluation gate with software fixtures, not research data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diabetes_ai import freeze, metrics, policy
from diabetes_ai.config import load_config
from diabetes_ai.provenance import ArtifactError, artifact_record, json_bytes, verified_json
from diabetes_ai.schema import eligible_question_features, load_schema
from diabetes_ai.training import model_keys

ROOT = Path(__file__).resolve().parents[1]


def test_freeze_validation_then_test_once_and_reject_changed_policy(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_bytes((ROOT / "config/experiment_train.yaml").read_bytes())
    config = load_config(config_path)
    settings = config.as_dict()
    schema = load_schema(ROOT / "config/questions.yaml")
    ten = eligible_question_features(schema)[:10]
    sets = {"full": schema["question_sets"]["full"], "f5": ten[:5], "f10": ten, "follow_up": ten[5:]}
    monkeypatch.chdir(tmp_path)
    directory = Path("models/core-v1-training")
    directory.mkdir(parents=True)
    training_path = directory / "training_manifest.json"
    training_path.write_text("software fixture", encoding="utf-8")
    models = {key: {"family": key.split("/")[0], "feature_set": key.split("/")[1]}
              for key in model_keys(settings)}
    training = {"sets": sets, "models": models, "calibration": {"method": "sigmoid"}}
    split_path = Path("data/processed/split_manifest.json")
    split_path.parent.mkdir(parents=True)
    split_path.write_text("software fixture", encoding="utf-8")
    Path("reports").mkdir()
    Path("reports/split_summary.json").write_bytes(json_bytes({"manifest_sha256": artifact_record(split_path)["sha256"]}))
    record = artifact_record(split_path)
    split = {key: record for key in ("raw", "metadata", "source_manifest", "cleaned", "questions")}
    split.update({"dataset_id": 891, "target": "Diabetes_binary", "row_id_algorithm": "fixture",
                  "split_algorithm": "fixture", "indices": {key: record for key in ("train", "validation", "test")},
                  "intended_proportions": {}, "actual_proportions": {},
                  "partition_counts": {"validation": {"rows": 4}}})
    for module in (freeze, policy):
        monkeypatch.setattr(module, "load_split", lambda _: (split, schema))
        monkeypatch.setattr(module, "load_training", lambda *_: (training, training_path))
    monkeypatch.setattr(freeze, "freeze_versions", lambda: {"python": "software fixture"})
    accesses = []

    def rows(manifest, name, *, frozen=False):
        accesses.append((name, frozen))
        y = np.array([0, 1, 0, 1])
        return pd.DataFrame({name: y for name in sets["full"]}), y, None

    for module in (policy, metrics):
        monkeypatch.setattr(module, "read_partition", rows)
        monkeypatch.setattr(module, "load_model", lambda *_: object())
        monkeypatch.setattr(module, "probabilities", lambda model, frame, names: np.where(frame[names[0]], .9, .1))
    target = freeze.frozen_path(settings)
    with pytest.raises(ArtifactError, match="Cannot read JSON artifact"):
        metrics.evaluate(config, target)
    assert not accesses
    manifest = policy.tune_policy(config)
    assert accesses == [("validation", False)]
    assert policy.tune_policy(config) == manifest
    original = target.read_bytes()
    report = metrics.evaluate(config, target)
    assert all(report["acceptance_checks"].values())
    assert list(report["comparison"]) == ["Full reference", "Fixed five", "Fixed ten", "Adaptive"]
    assert metrics.evaluate(config, target) == report
    assert accesses == [("validation", False), ("test", True)]
    changed = verified_json(target)
    changed["adaptive_policy"]["t5"] = 0.01
    target.write_bytes(json_bytes(changed))
    with pytest.raises(ArtifactError, match="Frozen manifest differs"):
        metrics.evaluate(config, target)
    target.write_bytes(original)
    assert accesses == [("validation", False), ("test", True)]
