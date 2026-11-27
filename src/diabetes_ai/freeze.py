"""Create and verify the local, immutable experiment freeze."""

from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .partitions import load_split, split_path
from .policy import acceptance_checks, acceptance_targets, family_choices
from .provenance import (ArtifactError, artifact_record, checked_artifact, code_hash, environment_versions,
                         json_bytes, run_directory, verified_json, write_immutable)
from .schema import eligible_question_features
from .training import load_training


def frozen_path(settings):
    return run_directory(settings) / "frozen.json"


def freeze_versions():
    record = artifact_record("reports/environment.json")
    lock = artifact_record("requirements.lock")
    recorded = verified_json(checked_artifact(record, Path.cwd()))
    runtime = environment_versions()
    if (recorded["python"] != runtime["python"] or recorded["package_version"] != runtime["diabetes_ai"]
            or recorded["requirements_lock_sha256"] != lock["sha256"]
            or any(metadata.version(name) != version for name, version in recorded["packages"].items())):
        raise ArtifactError("Runtime differs from recorded, locked dependency versions")
    return {"python": runtime["python"], "package": runtime["diabetes_ai"], "dependencies": recorded["packages"],
            "record": record, "lock": lock}


def assemble(config, split, schema, training, report_path, report, timestamp):
    settings = config.as_dict()
    root = Path.cwd()
    dataset = {key: split[key] for key in ("raw", "metadata", "source_manifest", "cleaned")}
    sets = training["sets"]
    report_winner = report["selected_routing"]
    choices = family_choices(report["fixed"], settings)
    thresholds = {key: row["threshold"] for key, row in report["thresholds"].items()}
    targets = acceptance_targets(settings)
    manifest_path = run_directory(settings) / "training_manifest.json"
    if (report["partition"] != "validation" or report["feasible"] is not True or not report_winner
            or report["family_choices"] != choices or report["acceptance_targets"] != targets
            or report["training"] != artifact_record(manifest_path)
            or report["configuration_sha256"] != config.sha256
            or report["rows"] != split["partition_counts"]["validation"]["rows"]
            or set(thresholds) != set(training["models"])
            or any(not 0 <= value <= 1 for value in thresholds.values())):
        raise ArtifactError("Validation report does not support an experiment freeze")
    full, five, ten = (choices[key] for key in ("full_reference", "fixed_five", "fixed_ten"))
    policy = report_winner["policy"]
    observed = report["adaptive"]
    checks = acceptance_checks(observed["average_precision"], observed["recall"], observed["feature_questions"]["mean"],
                               report["fixed"][full]["average_precision"], report["fixed"][ten]["recall"], targets)
    if (not all(checks.values()) or checks != report_winner["checks"]
            or not 0 <= policy["L"] <= policy["U"] <= 1
            or policy["t5"] != thresholds[five] or policy["t10"] != thresholds[ten]):
        raise ArtifactError("Frozen routing must be feasible and reuse the chosen fixed thresholds")
    options = settings["selection"]["fixed_threshold"]
    code_paths = [*root.glob("src/diabetes_ai/**/*.py"), *root.glob("src/diabetes_ai/resources/*.json"),
                  *root.glob("scripts/*.py"), *root.glob("app/*.py")]
    config_record = artifact_record(config.path)
    if config_record["sha256"] != config.source_sha256:
        raise ArtifactError("Configuration file changed after it was read")
    split_record = artifact_record(split_path(settings))
    summary = verified_json(Path(settings["paths"]["reports"]) / "split_summary.json")
    if summary["manifest_sha256"] != split_record["sha256"]:
        raise ArtifactError("Split manifest does not match the original split summary")
    return {
        "manifest_version": "1.0.0", "experiment_id": settings["experiment_id"], "state": "frozen",
        "frozen_at_utc": timestamp,
        "dataset": {**dataset, "id": split["dataset_id"], "target_column": split["target"],
                    "source_value_mapping": schema["target"]["binary_mapping"]},
        "split": {"manifest": split_record, "row_id_algorithm": split["row_id_algorithm"],
                  "indices": split["indices"], "intended_proportions": split["intended_proportions"],
                  "actual_proportions": split["actual_proportions"], "group_policy": split["split_algorithm"]},
        "configuration": {"artifact": config_record, "canonical_sha256": config.sha256},
        "code_sha256": code_hash(code_paths),
        "schema": {"artifact": split["questions"], "version": schema["schema_version"],
                   "verified_questionnaire_features": eligible_question_features(schema), **sets},
        "models": training["models"], "family_choices": choices, "calibration": training["calibration"],
        "fixed_thresholds": {"values": thresholds, "selection_partition": "validation_only",
                             "objective": options["objective"], "tie_break": options["tie_break"]},
        "adaptive_policy": {**policy, "uncertainty_rule": "L_le_p5_le_U", "feature_question_counts": [5, 10],
                            "score_rule": "p10 if routed, p5 otherwise",
                            "decision_rule": "score >= t10 if routed, score >= t5 otherwise"},
        "seed": settings["seed"], "versions": freeze_versions(), "acceptance_targets": targets,
        "validation_selection": {"report": artifact_record(report_path), "full_reference_metric": "average_precision_score",
                                 "feasible": True, "selection_rules": "Validation AP, then configured family priority; "
                                 "routing maximizes AP subject to all targets, then mean questions, then L and U."},
    }


def freeze_run(config, split, schema, training, report_path, report):
    manifest = assemble(config, split, schema, training, report_path, report,
                        datetime.now(timezone.utc).isoformat())
    write_immutable(frozen_path(config.as_dict()), json_bytes(manifest))
    return manifest


def load_frozen(config, path, *, for_evaluation=False):
    try:
        settings = config.as_dict()
        path = Path(path).resolve()
        if path != frozen_path(settings):
            raise ArtifactError(f"Only the local freeze for this experiment is accepted: {frozen_path(settings)}")
        frozen = verified_json(path)
        timestamp = datetime.fromisoformat(frozen["frozen_at_utc"])
        if timestamp.utcoffset() != timezone.utc.utcoffset(None):
            raise ArtifactError("Freeze timestamp must be UTC")
        split, schema = load_split(config)
        training, _ = load_training(config, split, schema)
        report_path = checked_artifact(frozen["validation_selection"]["report"], Path.cwd())
        if report_path != run_directory(settings, "reports") / "validation.json":
            raise ArtifactError("Freeze must reference this experiment's own validation report")
        report = verified_json(report_path)
        expected = assemble(config, split, schema, training, report_path, report, frozen["frozen_at_utc"])
        if json_bytes(frozen) != json_bytes(expected):
            raise ArtifactError("Frozen manifest differs from checked code, data, configuration, models or policy")
        for name, record in split["indices"].items():
            if for_evaluation or name != "test":
                checked_artifact(record, Path.cwd())
        return frozen, split, schema
    except (KeyError, TypeError, ValueError, OSError, metadata.PackageNotFoundError) as error:
        raise ArtifactError(f"Invalid or unverifiable freeze: {error}") from error
