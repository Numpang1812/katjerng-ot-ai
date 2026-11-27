"""Synthetic fixtures verify software invariants, never research performance."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diabetes_ai.config import load_config
from diabetes_ai.data import (inspect_frame, make_partitions, modeling_feature_names,
                              stable_row_ids, validate_labels, validate_partitions)
from diabetes_ai.provenance import ArtifactError
from diabetes_ai.schema import (SchemaNotAuditedError, encode_answer, eligible_question_features,
                               load_schema, validate_question_schema)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def schema():
    return load_schema(ROOT / "config/questions.yaml")


@pytest.fixture
def fixture_data(schema):
    settings = load_config(ROOT / "config/experiment.yaml").as_dict()
    # Arbitrary valid answers and labels in a small fixture; no source claims.
    rows = 120
    values = {"ID": np.arange(rows), "Diabetes_binary": np.tile([0, 0, 1], rows // 3)}
    for question in schema["features"]:
        domain = question["allowed_codes"]
        value = domain[0] if isinstance(domain, list) else max(12, domain["minimum"]) if question["feature_name"] == "BMI" else domain["minimum"]
        values[question["feature_name"]] = np.full(rows, value)
    frame = pd.DataFrame(values)
    variables = [{"name": name, "role": "ID" if name == "ID" else "Target" if name == "Diabetes_binary" else "Feature"}
                 for name in frame.columns]
    metadata = {"data": {"variables": variables, "target_col": ["Diabetes_binary"], "abstract": "synthetic software fixture"}}
    return frame, metadata, settings


@pytest.mark.parametrize("labels", [[0, 1, 2], [0, 1, -1], [0, 1, np.nan], [0, 1, .5], [True, False], ["0", "1"], [0, 0], []])
def test_invalid_label_codes_fail(labels):
    with pytest.raises(ArtifactError):
        validate_labels(labels)


def test_split_disjoint_complete_and_repeatable():
    y = np.tile([0, 0, 0, 1], 100)
    first = make_partitions(y, seed=42)
    second = make_partitions(y, seed=42)
    validate_partitions(first, len(y))
    assert [len(first[name]) for name in ("train", "validation", "test")] == [280, 60, 60]
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
        assert np.mean(y[first[name]]) == .25


def test_grouped_repeat_respondents_stay_together():
    groups = np.repeat(np.arange(40), 3)
    y = np.tile([0, 0, 1], 40)
    first = make_partitions(y, groups=groups)
    second = make_partitions(y, groups=groups)
    validate_partitions(first, len(y), groups=groups)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    assert not set(groups[first["train"]]) & set(groups[first["test"]])


def test_overlap_or_missing_coverage_rejected():
    with pytest.raises(ArtifactError, match="disjoint"):
        validate_partitions({"train": np.array([0, 1]), "validation": np.array([1]), "test": np.array([3])}, 4)
    with pytest.raises(ArtifactError, match="cover"):
        validate_partitions({"train": np.array([0]), "validation": np.array([1]), "test": np.array([2])}, 4)


def test_duplicate_answers_have_distinct_stable_lineage_ids():
    ids = stable_row_ids("a" * 64, 3)
    assert len(set(ids)) == 3
    assert ids == stable_row_ids("a" * 64, 3)
    assert ids != stable_row_ids("b" * 64, 3)
    assert ids[0].endswith(":000000000")


def test_ids_target_and_direct_status_excluded(fixture_data, schema):
    frame, metadata, settings = fixture_data
    assert modeling_feature_names(metadata, schema, settings) == schema["question_sets"]["full"]
    metadata["data"]["variables"] += [{"name": "other_ID", "role": "ID"},
                                      {"name": "Diabetes_reported", "role": "Feature"}]
    names = modeling_feature_names(metadata, schema, settings)
    assert not {"ID", "row_id", "Diabetes_binary", "other_ID", "Diabetes_reported"}.intersection(names)


def test_audit_retains_duplicates_and_extremes(fixture_data, schema):
    frame, metadata, settings = fixture_data
    frame.loc[0, "BMI"] = 98
    findings = inspect_frame(frame, metadata, schema, settings)
    assert findings["ready_for_split"]
    assert findings["duplicate_observations_after_first"] > 0
    assert findings["cleaning"]["rows_after"] == len(frame)
    assert findings["cleaning"]["class_counts_before"] == findings["cleaning"]["class_counts_after"]
    assert findings["columns"]["BMI"]["maximum"] == 98
    assert findings["columns"]["BMI"]["illegal_codes"] == 0


@pytest.mark.parametrize("name,value", [("Diabetes_binary", 2), ("Age", 14), ("GenHlth", 0), ("Income", 99),
                                       ("MentHlth", 31), ("PhysHlth", -1), ("HighBP", 7)])
def test_audit_flags_illegal_codes(fixture_data, schema, name, value):
    frame, metadata, settings = fixture_data
    frame.loc[0, name] = value
    findings = inspect_frame(frame, metadata, schema, settings)
    assert not findings["ready_for_split"]
    assert findings["columns"][name]["illegal_codes"] == 1
    assert findings["cleaning"]["rows_after"] is None


def test_missing_values_block_cleaning(fixture_data, schema):
    frame, metadata, settings = fixture_data
    frame["HighChol"] = frame["HighChol"].astype(float)
    frame.loc[0, "HighChol"] = np.nan
    findings = inspect_frame(frame, metadata, schema, settings)
    assert findings["columns"]["HighChol"]["missing"] == 1
    assert not findings["ready_for_split"]


@pytest.mark.parametrize("feature,answer,expected", [
    ("HighBP", "yes", 1), ("CholCheck", "no", 0), ("Smoker", " YES ", 1),
    ("Sex", "female", 0), ("Sex", "male", 1),
    ("GenHlth", "very good", 2), ("Age", "18-24", 1), ("Age", "80 or older", 13),
    ("Education", "high school graduate or GED", 4), ("Income", "$75,000 or more", 8),
    ("MentHlth", 0, 0), ("PhysHlth", 30, 30),
])
def test_known_answer_code_mappings(schema, feature, answer, expected):
    result = encode_answer(feature, answer, schema)
    assert result.status == "complete"
    assert result.value == expected


@pytest.mark.parametrize("feature,answer", [("HighBP", None), ("HighBP", "unknown"), ("HighBP", True),
                                          ("Sex", "unspecified"), ("MentHlth", 31), ("PhysHlth", .5),
                                          ("BMI", 28), ("Fruits", "yes"), ("unknown_feature", 0)])
def test_unsupported_answers_explicitly_incomplete(schema, feature, answer):
    result = encode_answer(feature, answer, schema)
    assert result.status == "incomplete"
    assert result.value is None
    assert result.reason


def test_unresolved_question_cannot_enter_subset(schema):
    schema = copy.deepcopy(schema)
    eligible = eligible_question_features(schema)
    ten = ["BMI"] + eligible[:9]
    schema["question_sets"].update(f5=ten[:5], f10=ten, follow_up=ten[5:])
    with pytest.raises(SchemaNotAuditedError, match="Unresolved"):
        validate_question_schema(schema)
