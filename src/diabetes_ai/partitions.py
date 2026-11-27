"""Verified, partition-scoped access to the immutable audited dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .data import class_counts, validate_labels
from .provenance import ArtifactError, checked_artifact, environment_versions, verified_json
from .schema import load_schema


def split_path(settings):
    return Path(settings["paths"]["processed"]) / "split_manifest.json"


def load_split(config):
    settings = config.as_dict()
    root = Path.cwd()
    manifest = verified_json(split_path(settings))
    audit = verified_json(checked_artifact(manifest["audit_manifest"], root))
    if (audit.get("source_kind") != "real_uci_download"
            or not audit["findings"]["ready_for_split"]
            or manifest["versions"] != environment_versions()
            or audit["configuration_sha256"] != manifest["configuration_sha256"]
            or manifest["dataset_id"] != settings["dataset"]["id"]
            or manifest["seed"] != settings["seed"]
            or manifest["intended_proportions"] != {k: settings["split"][k] for k in ("train", "validation", "test")}):
        raise ArtifactError("Split is incompatible with the audited source, seed, proportions, or environment")
    for field in ("raw", "metadata", "source_manifest", "questions", "cleaned"):
        if audit[field] != manifest[field]:
            raise ArtifactError(f"Audit and split disagree on {field}")
        checked_artifact(manifest[field], root)
    schema_path = checked_artifact(manifest["questions"], root)
    schema = load_schema(schema_path)
    dataset = settings["dataset"]
    group = manifest["grouping"]
    full = manifest["modeling_features"]
    forbidden = set(schema["forbidden_feature_columns"]) | set(settings["feature_subsets"]["excluded_direct_status_columns"] or [])
    forbidden.update(name for name in (dataset["respondent_id_column"], dataset["audited_target_column"]) if name)
    if (schema_path != Path(settings["schema"]["resource"]).resolve()
            or schema["target"]["feature_name"] != manifest["target"]
            or manifest["target"] != dataset["audited_target_column"]
            or schema["target"]["binary_mapping"] != settings["target"]["source_value_mapping"]
            or group["confirmed_repeats"] is not dataset["repeated_respondents_confirmed"]
            or group["used"] is not (dataset["repeated_respondents_confirmed"] is True)
            or group["respondent_id_column"] != dataset["respondent_id_column"]
            or full != audit["findings"]["modeling_features"]
            or full != settings["feature_subsets"]["full"] or forbidden.intersection(full)):
        raise ArtifactError("Configuration, audit and split disagree on target, grouping, questions or features")
    return manifest, schema


def read_partition(manifest, name, *, frozen=False):
    if name not in ("train", "validation", "test") or (name == "test" and not frozen):
        raise ArtifactError("Test partition access requires a verified freeze")
    root = Path.cwd()
    positions = np.load(checked_artifact(manifest["indices"][name], root), allow_pickle=False)
    total = sum(part["rows"] for part in manifest["partition_counts"].values())
    expected = manifest["partition_counts"][name]
    if (positions.ndim != 1 or positions.dtype.kind not in "iu" or len(positions) != expected["rows"]
            or not len(positions) or (positions >= total).any() or (positions < 0).any()
            or (positions[1:] <= positions[:-1]).any()):
        raise ArtifactError(f"Invalid saved row indices for {name}")
    mask = np.zeros(total + 1, dtype=bool)
    mask[0] = True
    mask[positions + 1] = True
    group = manifest["grouping"]
    group_column = group["respondent_id_column"] if group["used"] else None
    columns = [*manifest["modeling_features"], manifest["target"]] + ([group_column] if group_column else [])
    frame = pd.read_csv(checked_artifact(manifest["cleaned"], root), usecols=columns,
                        skiprows=lambda row: row >= len(mask) or not mask[row])
    labels = validate_labels(frame[manifest["target"]])
    if len(frame) != len(positions) or class_counts(labels) != expected["class_counts"]:
        raise ArtifactError(f"Saved rows/classes differ from manifest for {name}")
    if group_column and frame[group_column].isna().any():
        raise ArtifactError(f"Missing respondent IDs in {name}")
    groups = frame[group_column].to_numpy() if group_column else None
    return frame[manifest["modeling_features"]], labels, groups


def cv_indices(features, labels, groups, folds, seed):
    cv = (StratifiedKFold(folds, shuffle=True, random_state=seed) if groups is None
          else StratifiedGroupKFold(folds, shuffle=True, random_state=seed))
    indices = list(cv.split(features, labels, groups))
    for fit, held in indices:
        if len(np.unique(labels[fit])) != 2 or len(np.unique(labels[held])) != 2:
            raise ArtifactError("Each CV fold must contain both classes")
        if groups is not None and np.intersect1d(groups[fit], groups[held]).size:
            raise ArtifactError("Confirmed respondent leaked across CV")
    return indices
