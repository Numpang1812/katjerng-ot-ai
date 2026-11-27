"""Verified UCI audit and immutable stratified splits; no predictive evaluation."""

import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .provenance import (ArtifactError, acquire_uci, artifact_record, checked_artifact,
                         environment_versions, json_bytes, sha256_file, verified_json,
                         write_immutable)
from .schema import eligible_question_features, load_schema

PARTITIONS = ("train", "validation", "test")
ROW_ID_ALGORITHM = "uci891:<complete_raw_csv_sha256>:<zero_based_original_row_position_9_digits>"


def stable_row_ids(raw_sha256: str, count: int) -> list[str]:
    if len(raw_sha256) != 64 or any(c not in "0123456789abcdef" for c in raw_sha256):
        raise ArtifactError("Stable row IDs require the complete raw CSV SHA-256")
    return [f"uci891:{raw_sha256}:{index:09d}" for index in range(count)]


def validate_labels(labels) -> np.ndarray:
    values = np.asarray(labels)
    if values.ndim != 1 or not len(values):
        raise ArtifactError("Binary labels must be a nonempty one-dimensional array")
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
        raise ArtifactError("Labels must contain only integer-valued 0/1; missing and unknown labels are unsupported")
    if set(values) != {0, 1}:
        raise ArtifactError("Both reported-status classes are required for stratification")
    return values.astype(np.int64)


def class_counts(labels) -> dict:
    return {str(label): int(np.count_nonzero(np.asarray(labels) == label)) for label in (0, 1)}


def modeling_feature_names(metadata: dict, schema: dict, config: dict) -> list[str]:
    variables = metadata["data"]["variables"]
    forbidden = set(schema["forbidden_feature_columns"])
    forbidden.update(config["feature_subsets"]["excluded_direct_status_columns"] or [])
    forbidden.update(v["name"] for v in variables if v["role"] in ("ID", "Target"))
    if config["dataset"]["respondent_id_column"]:
        forbidden.add(config["dataset"]["respondent_id_column"])
    # Additional direct diabetes-status columns require explicit audit, never
    # automatic inclusion under a Feature role.
    return [v["name"] for v in variables if v["role"] == "Feature"
            and v["name"] not in forbidden and "diabet" not in v["name"].casefold()]


def inspect_frame(frame: pd.DataFrame, metadata: dict, schema: dict, config: dict) -> dict:
    """Audit all rows/labels without filtering, balancing, deduplicating, or fitting."""
    variables = metadata["data"]["variables"]
    expected = [v["name"] for v in variables]
    if frame.columns.tolist() != expected:
        raise ArtifactError(f"Actual columns differ from UCI metadata. Actual={frame.columns.tolist()}; metadata={expected}")
    target = metadata["data"]["target_col"]
    if target != ["Diabetes_binary"] or target != [schema["target"]["feature_name"]]:
        raise ArtifactError("Actual UCI target differs from verified binary question schema")
    target = target[0]
    if config["dataset"]["audited_target_column"] != target or config["target"]["source_value_mapping"] != {"0": 0, "1": 1}:
        raise ArtifactError("Configuration must retain the audited UCI 0/1 identity mapping")
    feature_names = modeling_feature_names(metadata, schema, config)
    if feature_names != [q["feature_name"] for q in schema["features"]] or feature_names != config["feature_subsets"]["full"]:
        raise ArtifactError("Modeling feature list differs from audited question/full-feature order")
    domains = {q["feature_name"]: q["allowed_codes"] for q in schema["features"]}
    domains[target] = [0, 1]
    columns = {}
    for name, domain in domains.items():
        original = frame[name]
        numeric = pd.to_numeric(original, errors="coerce")
        missing = original.isna()
        nonnumeric = numeric.isna() & ~missing
        finite = pd.Series(np.isfinite(numeric.to_numpy(dtype=float)), index=frame.index)
        integer = finite & (numeric == np.floor(numeric))
        if isinstance(domain, list):
            legal = integer & numeric.isin(domain)
        else:
            legal = integer & (numeric >= domain["minimum"])
            if domain["maximum"] is not None:
                legal &= numeric <= domain["maximum"]
        illegal = ~missing & ~legal
        observed_finite = numeric[finite]
        columns[name] = {
            "missing": int(missing.sum()), "non_numeric": int(nonnumeric.sum()),
            "non_finite": int((~finite & ~missing & ~nonnumeric).sum()),
            "illegal_codes": int(illegal.sum()),
            "illegal_value_counts": {str(k): int(v) for k, v in original[illegal].value_counts(dropna=False).items()},
            "minimum": float(observed_finite.min()) if len(observed_finite) else None,
            "maximum": float(observed_finite.max()) if len(observed_finite) else None,
        }
    ids = [v["name"] for v in variables if v["role"] == "ID"]
    id_audit = {}
    for name in ids:
        id_audit[name] = {
            "missing": int(frame[name].isna().sum()), "unique": int(frame[name].nunique()),
            "duplicated_after_first": int(frame[name].duplicated().sum()),
            "sequential_zero_based": bool(np.array_equal(frame[name].to_numpy(), np.arange(len(frame)))),
        }
    observations = frame[feature_names + [target]]
    ready = not any(c["missing"] or c["illegal_codes"] for c in columns.values())
    mismatches = []
    if len(frame) != 253680:
        mismatches.append(f"Proposal expects 253680 rows; actual file has {len(frame)}")
    if len(feature_names) != 21:
        mismatches.append(f"Proposal expects 21 inputs; actual modeling inputs count is {len(feature_names)}")
    abstract = metadata["data"].get("abstract", "")
    if "35 features" in abstract:
        mismatches.append("UCI narrative says 35 features, while its structured metadata and actual file expose 21 inputs")
    mismatches.extend([
        "UCI narrative/class-label prose describes three statuses; actual downloaded target is binary 0/1",
        "UCI mental/physical-health descriptions say 1-30; actual file includes valid zero-day answers",
        "UCI links a 2014 BRFSS page while its external source is commonly labeled 2015; exact upstream year/recipe remains unresolved",
    ])
    return {
        "ready_for_split": ready, "shape": list(frame.shape), "actual_columns": frame.columns.tolist(),
        "modeling_features": feature_names, "target": target,
        "binary_label_counts": class_counts(frame[target]),
        "actual_target_value_counts": {str(k): int(v) for k, v in frame[target].value_counts(dropna=False).items()},
        "columns": columns, "id_audit": id_audit,
        "duplicate_observations_after_first": int(observations.duplicated().sum()),
        "rows_in_duplicate_observations": int(observations.duplicated(keep=False).sum()),
        "duplicate_feature_vectors_after_first": int(frame[feature_names].duplicated().sum()),
        "repeated_respondents_confirmed": config["dataset"]["repeated_respondents_confirmed"],
        "respondent_id_column": config["dataset"]["respondent_id_column"],
        "eligible_questionnaire_features": eligible_question_features(schema),
        "unresolved_questionnaire_features": [q["feature_name"] for q in schema["features"]
                                              if q["verification"]["status"] != "verified"],
        "mismatches": mismatches,
        "cleaning": {
            "policy": "No row removal, imputation, balancing, deduplication, extreme clipping, or rescaling. Validate and serialize integer-valued codes; add stable lineage ID.",
            "rows_before": len(frame), "rows_after": len(frame) if ready else None,
            "class_counts_before": class_counts(frame[target]),
            "class_counts_after": class_counts(frame[target]) if ready else None,
            "dropped_rows": 0,
        },
    }


def _read_raw_csv(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    if len(header) != len(set(header)):
        raise ArtifactError("Raw CSV contains duplicate column names")
    try:
        return pd.read_csv(path)
    except (ValueError, pd.errors.ParserError) as error:
        raise ArtifactError(f"Cannot parse supported UCI CSV: {error}") from error


def audit(config):
    settings = config.as_dict()
    raw_dir, processed = Path(settings["paths"]["raw"]), Path(settings["paths"]["processed"])
    schema_path = Path(settings["schema"]["resource"])
    schema = load_schema(schema_path)
    source, metadata = acquire_uci(raw_dir)
    if schema["metadata_sha256"] != source["files"]["metadata"]["sha256"]:
        raise ArtifactError("Question definitions reference a different UCI metadata snapshot; review source change explicitly")
    raw_path = checked_artifact(source["files"]["data"], raw_dir)
    frame = _read_raw_csv(raw_path)
    findings = inspect_frame(frame, metadata, schema, settings)
    summary = {
        "manifest_version": "1.0.0", "dataset_id": 891, "source_kind": "real_uci_download",
        "retrieved_at_utc": source["files"]["data"]["retrieved_at_utc"],
        "source_url": source["files"]["data"]["source_url"],
        "source_manifest": artifact_record(raw_dir / "source_manifest.json"),
        "raw": artifact_record(raw_path), "metadata": artifact_record(raw_dir / source["files"]["metadata"]["path"]),
        "questions": artifact_record(schema_path), "configuration_sha256": config.sha256,
        "row_id_algorithm": ROW_ID_ALGORITHM, "versions": environment_versions(), "findings": findings,
    }
    reports = Path(settings["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "data_audit.md").write_text(render_audit_report(summary), encoding="utf-8", newline="\n")
    if not findings["ready_for_split"]:
        write_immutable(reports / "data_audit_failed.json", json_bytes(summary))
        raise ArtifactError("Audit found missing/illegal codes; see reports/data_audit.md. No rows were guessed or dropped; split blocked")
    validate_labels(frame[findings["target"]])
    clean = frame.copy()
    for name in findings["modeling_features"] + [findings["target"]]:
        clean[name] = pd.to_numeric(clean[name]).astype(np.int64)
    clean.insert(0, "row_id", stable_row_ids(summary["raw"]["sha256"], len(clean)))
    cleaned_path = processed / f"cleaned_{summary['raw']['sha256'][:16]}.csv"
    write_immutable(cleaned_path, clean.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    summary["cleaned"] = artifact_record(cleaned_path)
    write_immutable(processed / "audit_manifest.json", json_bytes(summary))
    write_immutable(reports / "data_audit.json", json_bytes(summary))
    # Include immutable cleaned artifact in the readable report after successful audit.
    (reports / "data_audit.md").write_text(render_audit_report(summary), encoding="utf-8", newline="\n")
    print(f"Audit complete: real UCI 891; rows={len(frame)}, inputs={len(findings['modeling_features'])}; labels={findings['binary_label_counts']}")
    print(f"Unresolved questionnaire features excluded from selection: {findings['unresolved_questionnaire_features']}")
    return summary


def make_partitions(labels, *, seed=42, groups=None) -> dict[str, np.ndarray]:
    y = validate_labels(labels)
    positions = np.arange(len(y), dtype=np.int64)
    try:
        if groups is None:
            train, held = train_test_split(positions, test_size=.30, random_state=seed, stratify=y)
            validation, test = train_test_split(held, test_size=.50, random_state=seed, stratify=y[held])
            result = {"train": train, "validation": validation, "test": test}
        else:
            groups = np.asarray(groups)
            if len(groups) != len(y) or pd.isna(groups).any() or len(np.unique(groups)) < 20:
                raise ArtifactError("Grouped 70/15/15 splitting requires nonmissing groups and at least 20 distinct respondents")
            # Twenty stratified group folds; 14/3/3 folds approximate 70/15/15.
            # Never divide a respondent to force exact row proportions.
            splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
            folds = [held for _, held in splitter.split(positions, y, groups)]
            result = {"train": np.concatenate(folds[:14]), "validation": np.concatenate(folds[14:17]),
                      "test": np.concatenate(folds[17:])}
    except ValueError as error:
        raise ArtifactError(f"Cannot create stratified split: {error}") from error
    result = {name: np.sort(indices.astype(np.int64)) for name, indices in result.items()}
    validate_partitions(result, len(y), groups=groups)
    if any(set(y[index]) != {0, 1} for index in result.values()):
        raise ArtifactError("Each split must contain both classes; insufficient data/group structure")
    return result


def validate_partitions(partitions: dict, row_count: int, groups=None) -> None:
    if set(partitions) != set(PARTITIONS):
        raise ArtifactError("Split must have exactly train/validation/test partitions")
    for name, positions in partitions.items():
        positions = np.asarray(positions)
        if positions.ndim != 1 or positions.dtype.kind not in "iu" or not len(positions):
            raise ArtifactError(f"Partition {name} must contain nonempty integer row indices")
        if (positions < 0).any() or (positions >= row_count).any():
            raise ArtifactError(f"Partition {name} has out-of-range row indices")
    joined = np.concatenate(list(partitions.values()))
    if len(joined) != row_count or not np.array_equal(np.sort(joined), np.arange(row_count)):
        raise ArtifactError("Split indices must be disjoint and cover every cleaned row exactly once")
    if groups is not None:
        group_sets = [set(np.asarray(groups)[partitions[name]]) for name in PARTITIONS]
        if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i + 1, 3)):
            raise ArtifactError("Confirmed respondent appears in multiple partitions")


def split(config):
    settings = config.as_dict()
    processed = Path(settings["paths"]["processed"])
    audit_path = processed / "audit_manifest.json"
    audited = verified_json(audit_path)
    if audited.get("source_kind") != "real_uci_download" or not audited["findings"]["ready_for_split"]:
        raise ArtifactError("A successful real UCI audit is required before split")
    if audited["configuration_sha256"] != config.sha256 or audited["versions"] != environment_versions():
        raise ArtifactError("Audit configuration/environment differs; review changes and use a new experiment directory")
    for field in ("raw", "metadata", "source_manifest", "questions", "cleaned"):
        checked_artifact(audited[field], Path.cwd())
    frame = pd.read_csv(checked_artifact(audited["cleaned"], Path.cwd()))
    expected_ids = stable_row_ids(audited["raw"]["sha256"], len(frame))
    if frame["row_id"].tolist() != expected_ids:
        raise ArtifactError("Cleaned row lineage IDs differ from original raw positions")
    labels = frame[audited["findings"]["target"]].to_numpy()
    confirmed = settings["dataset"]["repeated_respondents_confirmed"] is True
    group_column = settings["dataset"]["respondent_id_column"]
    if confirmed and (group_column not in frame or frame[group_column].isna().any()):
        raise ArtifactError("Confirmed repeats require a present, nonmissing audited respondent ID")
    groups = frame[group_column].to_numpy() if confirmed else None
    partitions = make_partitions(labels, seed=settings["seed"], groups=groups)
    indices, counts, actual = {}, {}, {}
    for name, positions in partitions.items():
        buffer = io.BytesIO()
        np.save(buffer, positions, allow_pickle=False)
        path = processed / f"{name}_indices.npy"
        write_immutable(path, buffer.getvalue())
        indices[name] = artifact_record(path)
        counts[name] = {"rows": len(positions), "class_counts": class_counts(labels[positions])}
        actual[name] = len(positions) / len(frame)
    manifest = {
        "manifest_version": "1.0.0", "dataset_id": 891, "seed": settings["seed"],
        "artifact_paths_relative_to": "project_root",
        "audit_manifest": artifact_record(audit_path), "raw": audited["raw"], "metadata": audited["metadata"],
        "source_manifest": audited["source_manifest"], "cleaned": audited["cleaned"], "questions": audited["questions"],
        "configuration_sha256": config.sha256, "row_id_algorithm": ROW_ID_ALGORITHM,
        "modeling_features": audited["findings"]["modeling_features"], "target": audited["findings"]["target"],
        "indices": indices, "partition_counts": counts,
        "intended_proportions": {name: settings["split"][name] for name in PARTITIONS},
        "actual_proportions": actual,
        "proportion_deviations": {name: actual[name] - settings["split"][name] for name in PARTITIONS},
        "grouping": {"confirmed_repeats": settings["dataset"]["repeated_respondents_confirmed"],
                     "respondent_id_column": group_column, "used": confirmed,
                     "rationale": "Group only confirmed respondent identities; duplicate answers retained as distinct observations"},
        "split_algorithm": "20 stratified group folds, 14/3/3 allocation" if confirmed else
                           "stratified train_test_split 70/30 then stratified held-out 50/50, seed42 for both",
        "versions": environment_versions(),
    }
    write_immutable(processed / "split_manifest.json", json_bytes(manifest))
    reports = Path(settings["paths"]["reports"])
    write_immutable(reports / "split_summary.json", json_bytes({"manifest_sha256": sha256_file(processed / "split_manifest.json"),
                                                               "partition_counts": counts, "actual_proportions": actual}))
    (reports / "data_audit.md").write_text(render_audit_report(audited, manifest), encoding="utf-8", newline="\n")
    print(f"Split complete and verified: {counts}")
    print("No models trained or predictive performance inspected.")
    return manifest


def render_audit_report(summary: dict, split_manifest=None) -> str:
    findings = summary["findings"]
    lines = ["# Data audit — UCI 891", "", "This is a real UCI download audit, not a synthetic-fixture research result.",
             "No model training, predictions, or test-set performance evaluation occurred.", "",
             f"- Source: [{summary['source_url']}]({summary['source_url']})",
             f"- Retrieved (UTC): {summary['retrieved_at_utc']}",
             f"- Raw CSV SHA-256: `{summary['raw']['sha256']}`",
             f"- UCI metadata SHA-256: `{summary['metadata']['sha256']}`",
             f"- Questions SHA-256: `{summary['questions']['sha256']}`",
             f"- Configuration SHA-256: `{summary['configuration_sha256']}`",
             f"- Shape: {findings['shape'][0]:,} rows × {findings['shape'][1]} total columns.",
             f"- Binary label counts: {findings['binary_label_counts']}",
             f"- Actual target: `{findings['target']}`, 0=no reported diabetes, 1=reported prediabetes or diabetes.",
             "- Meaning follows UCI's binary target definition; upstream survey recoding is not independently reconstructed.",
             "- Task classifies reported current survey status, not diagnosis or onset.", "",
             "## Actual modeling inputs", "", ", ".join(f"`{name}`" for name in findings["modeling_features"]), "",
             "IDs (`ID`, generated `row_id`) and target are lineage/label fields only, excluded from modeling features.",
             "All input definitions and citations are in `config/questions.yaml`.", "",
             "## Source discrepancies", ""]
    lines += [f"- {note}." for note in findings["mismatches"]]
    lines += ["", "## Code, missingness, and range checks", "",
              "| Column | Missing | Illegal | Non-numeric | Non-finite | Minimum | Maximum |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, c in findings["columns"].items():
        lines.append(f"| {name} | {c['missing']} | {c['illegal_codes']} | {c['non_numeric']} | {c['non_finite']} | {c['minimum']} | {c['maximum']} |")
    lines += ["", "Legal domains use audited codes, not observed minimum/maximum as guessed codebooks.",
              "BMI only has a positive-integer structural domain because the exact upstream integer transformation is unresolved.",
              "BMI extremes are retained, with no clinical plausibility filtering.",
              "Zero-day physical/mental-health values are retained; original BRFSS no-days code is 88, whereas this derived UCI file uses 0.",
              "Do not pass original BRFSS unknown/refusal codes into this derived questionnaire.", "",
              "## Duplicate observations and identity", "",
              f"- Duplicate observations after first, excluding IDs but including target: {findings['duplicate_observations_after_first']:,}.",
              f"- Rows participating in duplicated observations: {findings['rows_in_duplicate_observations']:,}.",
              f"- Duplicate feature vectors after first, excluding IDs and target: {findings['duplicate_feature_vectors_after_first']:,}.",
              f"- ID audit: {findings['id_audit']}.",
              "- The UCI ID is unique and sequential in this snapshot; original respondent linkage is not independently documented.",
              "- Identical answers do not prove shared respondent identity. No blind deduplication occurs.",
              f"- Confirmed repeats: {findings['repeated_respondents_confirmed']}; respondent grouping column: {findings['respondent_id_column']}.",
              "- Null confirmation means unknown, not a claim that respondents cannot repeat.", "",
              "## Deterministic cleaning", "", findings["cleaning"]["policy"], "",
              f"Before: {findings['cleaning']['rows_before']:,} rows, labels {findings['cleaning']['class_counts_before']}.",
              f"After: {findings['cleaning']['rows_after']} rows, labels {findings['cleaning']['class_counts_after']}. Dropped: 0.",
              f"Stable row IDs: `{ROW_ID_ALGORITHM}`. Each duplicate answer row keeps its own original-position ID."]
    if "cleaned" in summary:
        lines += [f"Cleaned artifact: `{summary['cleaned']['path']}`; SHA-256 `{summary['cleaned']['sha256']}`."]
    lines += ["", "## Questionnaire readiness", "",
              "Verified candidates: " + ", ".join(findings["eligible_questionnaire_features"]) + ".",
              "Unresolved and ineligible for F5/F10: " + ", ".join(findings["unresolved_questionnaire_features"]) + ".",
              "Unresolved wording, human mappings, and actual prompt costs remain null; the schema records specific reasons.",
              "No F5/F10 choice was made in audit. The full offline input list includes all 21 valid derived columns.",
              "Unsupported/missing answers return explicit incomplete encoding; no guesses or imputation.", "",
              "## Partition audit", ""]
    if split_manifest is None:
        lines.append("Split has not yet been generated by this audit run. Run `python -m diabetes_ai split`.")
    else:
        lines += ["| Partition | Rows | Class 0 | Class 1 | Proportion |", "| --- | ---: | ---: | ---: | ---: |"]
        for name in PARTITIONS:
            count = split_manifest["partition_counts"][name]
            lines.append(f"| {name} | {count['rows']} | {count['class_counts']['0']} | {count['class_counts']['1']} | {split_manifest['actual_proportions'][name]:.6f} |")
        lines += ["", f"Algorithm: {split_manifest['split_algorithm']}.",
                  f"Deviations from intended proportions: {split_manifest['proportion_deviations']}.",
                  "Disjointness, full coverage, class presence, and confirmed-group isolation are checked before persisting indices.",
                  "Manifest: `data/processed/split_manifest.json`; all partition/data/schema references have SHA-256 hashes."]
    return "\n".join(lines) + "\n"
