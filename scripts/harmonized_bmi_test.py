"""Freeze and score the two prespecified corrected-label fixed BMI models."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diabetes_ai.config import load_config
from diabetes_ai.data import class_counts
from diabetes_ai.freeze import freeze_versions
from diabetes_ai.partitions import load_split, read_partition, split_path
from diabetes_ai.provenance import (ArtifactError, artifact_record, checked_artifact, code_hash,
                                    json_bytes, run_directory, verified_json, write_immutable)
from diabetes_ai.scoring import prompt_cost, summarize, write_plots
from diabetes_ai.training import load_model, probabilities
from scripts.harmonized_bmi_experiment import EXPECTED_CROSSWALK, TARGET_COLUMN, THREE_CLASS_SHA, UCI_TARGET

RUN_ID = "harmonized-bmi-cdc-v2"
MODEL_NAMES = ("uci_only_bmi", "uci_plus_cdc2019_bmi")


def paths_for(settings):
    identity = {**settings, "experiment_id": RUN_ID}
    models, reports = (run_directory(identity, kind) for kind in ("models", "reports"))
    return models, reports, models / "fixed_test_freeze.json"


def freeze_spec(config, split):
    """Verify all inputs except the held-out index file; no test rows are opened here."""
    settings, root = config.as_dict(), Path.cwd()
    model_dir, report_dir, _ = paths_for(settings)
    validation_path = report_dir / "validation.json"
    validation = verified_json(validation_path)
    cleaning_record = validation["cleaning_manifest"]
    cleaning = verified_json(checked_artifact(cleaning_record, root))
    inputs = cleaning["inputs"]
    split_record = artifact_record(split_path(settings))
    config_record = artifact_record(config.path)
    if (validation["experiment_id"] != RUN_ID or validation["partition"] != "corrected UCI validation only"
            or validation["target"] != TARGET_COLUMN or validation["state"] != "offline_not_frozen"
            or set(validation["results"]) != set(MODEL_NAMES)
            or inputs["split"] != split_record or inputs["configuration"] != config_record
            or inputs["uci_raw"] != split["raw"] or inputs["uci_three_class"]["sha256"] != THREE_CLASS_SHA
            or inputs["uci_target"] != {str(k): v for k, v in UCI_TARGET.items()}
            or cleaning["uci_crosswalk"] != EXPECTED_CROSSWALK
            or validation["validation"] != cleaning["counts"]["uci_validation"]
            or validation["validation"]["rows"] != split["partition_counts"]["validation"]["rows"]):
        raise ArtifactError("Validation report, label alignment, or split provenance does not match")
    summary_path = Path(settings["paths"]["reports"]) / "split_summary.json"
    if verified_json(summary_path)["manifest_sha256"] != split_record["sha256"]:
        raise ArtifactError("This is not the original audited UCI split")
    for record in (*cleaning["artifacts"].values(), inputs["uci_three_class"], inputs["cdc_archive"],
                   split["indices"]["train"], split["indices"]["validation"]):
        checked_artifact(record, root)
    training_code = [root / f"scripts/{name}.py" for name in ("harmonized_bmi_experiment", "bmi_experiment", "brfss2019_experiment")]
    training_code += sorted((root / "src/diabetes_ai").glob("*.py"))
    if code_hash(training_code) != inputs["code_sha256"]:
        raise ArtifactError("Training code differs from the cleaned-data provenance")
    features = inputs["features"]
    if len(features) != 10 or len(set(features)) != 10 or "BMI" not in features or not set(features) <= set(split["modeling_features"]):
        raise ArtifactError("Expected the audited ten fixed features including BMI")
    models = {}
    for name in MODEL_NAMES:
        row = validation["results"][name]
        checkpoint_path = model_dir / f"{name}.json"
        checkpoint = verified_json(checkpoint_path)
        if (checkpoint != row["model"] or checkpoint["cleaning_manifest"] != cleaning_record
                or checkpoint["features"] != features
                or not 0 <= row["threshold"]["threshold"] <= 1 or not row["threshold"]["recall_floor_met"]):
            raise ArtifactError(f"Invalid fitted record or validation threshold for {name}")
        artifact = checked_artifact(checkpoint["artifact"], root)
        if artifact != checkpoint_path.with_suffix(".joblib"):
            raise ArtifactError(f"Unexpected model artifact location for {name}")
        models[name] = {"checkpoint": artifact_record(checkpoint_path), "artifact": checkpoint["artifact"],
                        "training_rows": checkpoint["training_rows"], "threshold": row["threshold"]["threshold"]}
    return {
        "experiment": RUN_ID, "state": "frozen_fixed_test", "scope": "fixed BMI models only; no adaptive policy",
        "configuration": config_record, "configuration_sha256": config.sha256,
        "versions": freeze_versions(), "code_sha256": code_hash([*training_code, Path(__file__).resolve()]),
        "cleaning_manifest": cleaning_record, "validation_report": artifact_record(validation_path),
        "split": split_record, "test_indices": split["indices"]["test"], "test_rows": split["partition_counts"]["test"]["rows"],
        "three_class_source": inputs["uci_three_class"], "target_mapping": inputs["uci_target"],
        "features": features, "models": models, "threshold_source": "pre-existing corrected UCI validation",
        "reliability_bins": settings["evaluation"]["reliability_bins"],
        "goals": {"minimum_precision": 0.50, "minimum_recall": 0.70},
    }


def verify_freeze(path, expected):
    stored = verified_json(path)
    try:
        timestamp = datetime.fromisoformat(stored["frozen_at_utc"])
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactError("Freeze is missing its UTC timestamp") from error
    if timestamp.utcoffset() != timezone.utc.utcoffset(None) or stored != {**expected, "frozen_at_utc": stored["frozen_at_utc"]}:
        raise ArtifactError("Freeze differs from verified validation settings or artifacts")
    return stored


def create_freeze(config, split, path):
    expected = freeze_spec(config, split)
    if path.exists():
        return verify_freeze(path, expected)
    frozen = {**expected, "frozen_at_utc": datetime.now(timezone.utc).isoformat()}
    write_immutable(path, json_bytes(frozen))
    return frozen


def read_corrected_test(split, frozen):
    frame, old, _ = read_partition(split, "test", frozen=True)
    root = Path.cwd()
    indices = np.load(checked_artifact(frozen["test_indices"], root), allow_pickle=False)
    selected = set((indices + 1).tolist())
    source = checked_artifact(frozen["three_class_source"], root)
    original = pd.read_csv(source, usecols=["Diabetes_012"], skiprows=lambda n: n != 0 and n not in selected)["Diabetes_012"]
    if (len(original) != frozen["test_rows"] or not original.isin([0, 1, 2]).all()
            or not np.array_equal(original.eq(2), old == 1)):
        raise ArtifactError("Test labels do not match the verified original row alignment")
    return frame, original.map({int(k): v for k, v in frozen["target_mapping"].items()}).to_numpy()


def score_fixed(labels, scores, threshold, features, schema, bins):
    metrics = summarize(labels, scores, scores >= threshold, len(features), prompt_cost(schema, features), bins)
    c = metrics["confusion"]
    return {**metrics, "accuracy": (c["tn"] + c["tp"]) / len(labels),
            "f1": 2 * c["tp"] / max(2 * c["tp"] + c["fp"] + c["fn"], 1)}


def evaluate(config, split, schema, freeze_path, report_dir):
    if not freeze_path.is_file():
        raise ArtifactError("Freeze the validation thresholds first; no test data was opened")
    frozen = verify_freeze(freeze_path, freeze_spec(config, split))
    freeze_record = artifact_record(freeze_path)
    test_path = report_dir / "fixed_test.json"
    if test_path.exists():
        report = verified_json(test_path)
        if report["freeze"] != freeze_record:
            raise ArtifactError("Saved results belong to a different freeze")
        print(f"Final result already recorded: {test_path}")
        return report
    frame, labels = read_corrected_test(split, frozen)
    features, results = frozen["features"], {}
    with threadpool_limits(limits=1):
        for name, entry in frozen["models"].items():
            scores = probabilities(load_model(entry, features), frame, features)
            threshold = entry["threshold"]
            metrics = score_fixed(labels, scores, threshold, features, schema, frozen["reliability_bins"])
            checks = {k: metrics[k.removeprefix("minimum_")] >= v for k, v in frozen["goals"].items()}
            results[name] = {"validation_threshold": threshold, "metrics": metrics, "goal_checks": checks}
    plots = report_dir / "fixed_test_plots"
    write_plots(plots, {k: v["metrics"] for k, v in results.items()}, "Frozen fixed-model test")
    report = {"experiment": RUN_ID, "partition": "held-out UCI test", "rows": len(labels), "class_counts": class_counts(labels),
              "prevalence": float(labels.mean()), "freeze": freeze_record, "results": results, "goals": frozen["goals"]}
    write_immutable(test_path, json_bytes(report))
    for name, row in results.items():
        m = row["metrics"]
        print(name, " ".join(f"{key}={m[key]:.4f}" for key in ("accuracy", "precision", "recall", "f1", "average_precision")))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    args = parser.parse_args()
    try:
        config = load_config("config/experiment_train.yaml")
        _, reports, path = paths_for(config.as_dict())
        if args.stage == "evaluate" and not path.is_file():
            raise ArtifactError("Freeze the validation thresholds first; no test data was opened")
        split, schema = load_split(config)
        if args.stage == "freeze":
            create_freeze(config, split, path)
            print(f"Verified fixed-model freeze: {path}")
        else:
            evaluate(config, split, schema, path, reports)
    except (ArtifactError, OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
