"""Measure the offline value of stored BMI in the boosted short model."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import cross_val_score, train_test_split
from threadpoolctl import threadpool_limits

from diabetes_ai.config import load_config
from diabetes_ai.partitions import cv_indices, load_split, read_partition, split_path
from diabetes_ai.policy import pick_threshold
from diabetes_ai.provenance import (ArtifactError, artifact_record, code_hash, environment_versions,
                                    json_bytes, run_directory, verified_json, write_immutable)
from diabetes_ai.scoring import prompt_cost, summarize, write_plots
from diabetes_ai.training import load_model, probabilities, save_model

BMI = "BMI"
SELECTION_ROWS = 40000
SELECTION_FOLDS = 3


def replace_feature(features, removed):
    if BMI in features or removed not in features:
        raise ArtifactError("Expected a no-BMI feature set and one feature to replace")
    return [BMI if name == removed else name for name in features]


def estimator(seed, params):
    return HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **params)


def choose_replacement(frame, labels, groups, features, params, seed):
    if groups is None and len(labels) > SELECTION_ROWS:
        rows, _ = train_test_split(np.arange(len(labels)), train_size=SELECTION_ROWS,
                                   stratify=labels, random_state=seed)
        rows = np.sort(rows)
        frame, labels = frame.iloc[rows], labels[rows]
    folds = cv_indices(frame, labels, groups, SELECTION_FOLDS, seed)
    candidates = []
    for removed in features:
        names = replace_feature(features, removed)
        scores = cross_val_score(estimator(seed, params), frame[names], labels, cv=folds,
                                 scoring="average_precision", error_score="raise")
        candidates.append({"removed": removed, "features": names, "fold_ap": scores.tolist(),
                           "mean_ap": float(scores.mean())})
    # Keep original questionnaire order as the tie-break.
    winner = max(candidates, key=lambda row: row["mean_ap"])
    return {"winner": winner, "candidates": candidates, "rows": len(labels), "fit_partition": "train_only"}


def summarize_validation(labels, scores, features, schema, settings):
    cut = pick_threshold(labels, scores, settings["selection"]["fixed_threshold"])
    report = summarize(labels, scores, scores >= cut["threshold"], len(features), prompt_cost(schema, features),
                       settings["evaluation"]["reliability_bins"])
    c = report["confusion"]
    report["f1"] = 2 * c["tp"] / max(2 * c["tp"] + c["fp"] + c["fn"], 1)
    report["accuracy"] = (c["tp"] + c["tn"]) / len(labels)
    precision, recall, _ = precision_recall_curve(labels, scores)
    # Ignore the artificial final point (precision=1, recall=0, no predicted positives).
    subset = recall[:-1][precision[:-1] >= 0.50]
    return {"threshold": cut, "metrics": report,
            "highest_recall_at_precision_ge_0_50": float(subset.max()) if subset.size else None}


def run(config, run_id):
    settings = config.as_dict()
    root = Path.cwd()
    split, schema = load_split(config)
    baseline_path = Path(settings["paths"]["reports"]) / "boosted-low-intrusion-v1/validation.json"
    baseline = verified_json(baseline_path)
    entry = baseline["models"]["new_f10"]
    features = entry["features"]
    split_record = artifact_record(split_path(settings))
    if (baseline["inputs"]["split"] != split_record or baseline["inputs"]["configuration_sha256"] != config.sha256
            or features != baseline["selection"]["f10"] or len(set(features)) != 10 or BMI in features
            or not set(features + [BMI]) <= set(split["modeling_features"])):
        raise ArtifactError("Expected the verified boosted F10 baseline and its original UCI split and configuration")
    if run_id in (settings["experiment_id"], baseline["experiment_id"]):
        raise ArtifactError("Choose a separate BMI experiment ID")
    baseline_model = load_model(entry, features)
    params = entry["winner"]["parameters"]
    seed = settings["seed"]
    calibration = settings["training"]["calibration"]
    inputs = {"baseline_report": artifact_record(baseline_path), "baseline_model": entry["artifact"],
              "split": split_record, "questions": split["questions"], "config": artifact_record(config.path),
              "canonical_config_sha256": config.sha256, "versions": environment_versions(), "seed": seed,
              "parameters": params, "calibration": calibration, "selection_folds": SELECTION_FOLDS,
              "selection_sample_rows": SELECTION_ROWS,
              "code_sha256": code_hash([Path(__file__).resolve(), *sorted((root / "src/diabetes_ai").glob("*.py"))])}
    identity = {**settings, "experiment_id": run_id}
    model_dir = run_directory(identity)
    report_dir = run_directory(identity, "reports")
    write_immutable(model_dir / "inputs.json", json_bytes(inputs))
    x, y, groups = read_partition(split, "train")
    with threadpool_limits(limits=1):
        selection_path = model_dir / "selection.json"
        if selection_path.exists():
            saved = verified_json(selection_path)
            trace = saved["selection"]
            winner = trace["winner"]
            if saved["inputs"] != inputs or winner["features"] != replace_feature(features, winner["removed"]):
                raise ArtifactError("Replacement checkpoint differs from the experiment contract")
        else:
            print("Choosing the BMI replacement using training CV only", flush=True)
            trace = choose_replacement(x, y, groups, features, params, seed)
            write_immutable(selection_path, json_bytes({"inputs": inputs, "selection": trace}))
        print(f"Replacement: {trace['winner']['removed']} -> stored BMI", flush=True)
        models = {"current_f10": (baseline_model, entry)}
        folds = cv_indices(x, y, groups, calibration["cv_folds"], seed)
        for name, names in (("f11_plus_bmi", [*features, BMI]), ("f10_with_bmi", trace["winner"]["features"])):
            path = model_dir / f"{name}.joblib"
            checkpoint = path.with_suffix(".json")
            if checkpoint.exists():
                record = verified_json(checkpoint)
                if record["inputs"] != inputs or record["features"] != names:
                    raise ArtifactError(f"Saved model does not match this run: {checkpoint}")
                model = load_model(record, names)
            else:
                if path.exists():
                    raise ArtifactError(f"Existing model has no verified checkpoint: {path}")
                print(f"Training {name} on {len(y):,} UCI rows", flush=True)
                model = CalibratedClassifierCV(estimator(seed, params), cv=folds, method=calibration["method"],
                                               ensemble=False)
                model.fit(x[names], y)
                save_model(path, model)
                record = {"inputs": inputs, "features": names, "artifact": artifact_record(path),
                          "fit_partition": "train_only", "training_rows": len(y)}
                write_immutable(checkpoint, json_bytes(record))
            models[name] = (model, record)

        x_val, y_val, _ = read_partition(split, "validation")
        results = {}
        for name, (model, record) in models.items():
            names = record["features"]
            p = probabilities(model, x_val, names)
            results[name] = {"model": record, **summarize_validation(y_val, p, names, schema, settings)}
            m = results[name]["metrics"]
            print(f"{name}: AP={m['average_precision']:.4f} precision={m['precision']:.4f} recall={m['recall']:.4f} "
                  f"F1={m['f1']:.4f} accuracy={m['accuracy']:.4f} false_positives={m['confusion']['fp']}", flush=True)
    report = {"experiment_id": run_id, "partition": "UCI validation only", "rows": len(y_val),
              "prevalence": float(y_val.mean()), "inputs": inputs, "replacement_selection": trace,
              "results": results, "state": "offline_not_frozen"}
    write_plots(report_dir / "validation_plots", {name: row["metrics"] for name, row in results.items()}, "BMI validation")
    write_immutable(report_dir / "validation.json", json_bytes(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="boosted-bmi-v1")
    args = parser.parse_args()
    try:
        run(load_config("config/experiment_train.yaml"), args.run_id)
    except (ArtifactError, OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
