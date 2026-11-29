"""Validation-only follow-up: subgroup errors and corrected-label feature search."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import cross_val_score, train_test_split
from threadpoolctl import threadpool_limits

from diabetes_ai.config import load_config
from diabetes_ai.partitions import cv_indices, load_split, read_partition, split_path
from diabetes_ai.provenance import (ArtifactError, artifact_record, checked_artifact, code_hash, json_bytes,
                                    run_directory, verified_json, write_immutable)
from diabetes_ai.schema import eligible_question_features
from diabetes_ai.scoring import decision_metrics, write_plots
from diabetes_ai.training import load_model, probabilities, save_model
from scripts.bmi_experiment import estimator, summarize_validation
from scripts.harmonized_bmi_experiment import TARGET_COLUMN, fit_model

SOURCE_RUN = "harmonized-bmi-cdc-v2"
PERSONAL = {"Income", "Education", "MentHlth"}
CONTROL_NAMES = ("uci_only_bmi", "uci_plus_cdc2019_bmi")
SELECTION_ROWS = 24000
SELECTION_PARAMS = {"max_iter": 50, "max_leaf_nodes": 15, "min_samples_leaf": 40}


def subgroup_metrics(frame, labels, scores, threshold):
    """Apply the same threshold to everyone; report descriptive metrics by audited code."""
    age, sex = frame["Age"].to_numpy(), frame["Sex"].to_numpy()
    if not np.isin(age, np.arange(1, 14)).all() or not np.isin(sex, [0, 1]).all():
        raise ArtifactError("Unexpected codes in subgroup columns")
    groups = {"age": {"18–39": age <= 4, "40–59": (age >= 5) & (age <= 8), "60+": age >= 9},
              "sex": {"female": sex == 0, "male": sex == 1}}
    result = {}
    for dimension, buckets in groups.items():
        rows = {}
        for name, mask in buckets.items():
            if not mask.any():
                continue
            y = labels[mask]
            stats = decision_metrics(y, scores[mask] >= threshold)
            c = stats["confusion"]
            if not c["tp"] + c["fn"]:
                stats["recall"] = None
            if not c["tp"] + c["fp"]:
                stats["precision"] = None
            if not c["tn"] + c["fp"]:
                stats["false_positive_rate"] = None
            rows[name] = {**stats, "rows": len(y), "positive_rows": int(y.sum()), "prevalence": float(y.mean()),
                          "false_negative_rate": 1 - stats["recall"] if stats["recall"] is not None else None}
        result[dimension] = rows
    return result


def training_selection(frame, labels, candidates, seed, *, limit=10, params=SELECTION_PARAMS):
    if len(set(candidates)) != len(candidates) or len(candidates) < limit:
        raise ArtifactError("Not enough distinct eligible inputs")
    if len(labels) > SELECTION_ROWS:
        indices, _ = train_test_split(np.arange(len(labels)), train_size=SELECTION_ROWS,
                                      stratify=labels, random_state=seed)
        indices = np.sort(indices)
        frame, labels = frame.iloc[indices], labels[indices]
    folds = cv_indices(frame, labels, None, 3, seed)
    order, trace = [], []
    for _ in range(limit):
        scores = {}
        for name in candidates:
            if name not in order:
                values = cross_val_score(estimator(seed, params), frame[order + [name]], labels,
                                         cv=folds, scoring="average_precision", error_score="raise")
                scores[name] = float(values.mean())
        winner = max(scores, key=scores.get)
        order.append(winner)
        trace.append({"selected": winner, "mean_ap": scores})
    return {"features": order, "steps": trace, "rows": len(labels), "partition": "corrected UCI training only"}


def corrected_partition(split, name, cleaning):
    if name not in ("train", "validation"):
        raise ArtifactError("Follow-up cannot read the original test partition")
    frame, _, groups = read_partition(split, name)
    if groups is not None:
        raise ArtifactError("Unexpected grouped split for this exact UCI run")
    corrected = pd.read_csv(checked_artifact(cleaning["artifacts"][f"uci_{name}"], Path.cwd()))
    positions = np.load(checked_artifact(split["indices"][name], Path.cwd()), allow_pickle=False)
    anchors = cleaning["inputs"]["features"]
    if (not np.array_equal(positions, corrected["source_row"])
            or not np.array_equal(frame[anchors].to_numpy(), corrected[anchors].to_numpy())
            or set(corrected[TARGET_COLUMN].unique()) != {0, 1}):
        raise ArtifactError(f"Corrected {name} rows do not align with the original split")
    return frame, corrected[TARGET_COLUMN].to_numpy()


def evaluate(model, frame, labels, features, schema, settings, *, fixed=None):
    scores = probabilities(model, frame, features)
    row = summarize_validation(labels, scores, features, schema, settings)
    threshold = row["threshold"]["threshold"]
    if fixed is not None and (row["threshold"] != fixed["threshold"] or row["metrics"] != fixed["metrics"]):
        raise ArtifactError("Existing control metrics or thresholds did not reproduce")
    precision, recall, _ = precision_recall_curve(labels, scores)
    floor = settings["selection"]["fixed_threshold"]["recall_floor"]
    row["best_precision_at_recall_floor_on_validation_curve"] = float(precision[:-1][recall[:-1] >= floor].max())
    row["subgroups_at_fixed_threshold"] = subgroup_metrics(frame, labels, scores, threshold)
    return row


def run(config, run_id, *, diagnostics_only=False):
    settings, root = config.as_dict(), Path.cwd()
    split, schema = load_split(config)
    identity = {**settings, "experiment_id": run_id}
    if run_id in (SOURCE_RUN, settings["experiment_id"]):
        raise ArtifactError("Use a separate follow-up experiment ID")
    model_dir, reports = (run_directory(identity, kind) for kind in ("models", "reports"))
    reference_path = run_directory({**settings, "experiment_id": SOURCE_RUN}, "reports") / "validation.json"
    reference = verified_json(reference_path)
    cleaning = verified_json(checked_artifact(reference["cleaning_manifest"], root))
    train_inputs = cleaning["inputs"]
    if (reference["target"] != TARGET_COLUMN or reference["partition"] != "corrected UCI validation only"
            or train_inputs["configuration"] != artifact_record(config.path)
            or train_inputs["split"] != artifact_record(split_path(settings))):
        raise ArtifactError("Corrected-label controls differ from the original split or configuration")
    full = split["modeling_features"]
    eligible = set(eligible_question_features(schema))
    choices = [n for n in full if (n in eligible and n not in PERSONAL) or n == "BMI"]
    params, seed = train_inputs["model_parameters"], settings["seed"]
    inputs = {"control_report": artifact_record(reference_path), "cleaning_manifest": reference["cleaning_manifest"],
              "split": train_inputs["split"], "configuration": artifact_record(config.path),
              "parameters": params, "selection_sample": SELECTION_ROWS, "selection_parameters": SELECTION_PARAMS,
              "selection_candidates": choices, "code_sha256": code_hash(
                  [Path(__file__).resolve(), root / "scripts/bmi_experiment.py", root / "scripts/harmonized_bmi_experiment.py",
                   *sorted((root / "src/diabetes_ai").glob("*.py"))])}
    write_immutable(model_dir / "inputs.json", json_bytes(inputs))
    x_val, y_val = corrected_partition(split, "validation", cleaning)
    results = {}
    with threadpool_limits(limits=1):
        for name in CONTROL_NAMES:
            fixed = reference["results"][name]
            entry = fixed["model"]
            features = entry["features"]
            model = load_model(entry, features)
            results[name] = {"model": entry, **evaluate(model, x_val, y_val, features, schema, settings, fixed=fixed)}
        write_immutable(reports / "subgroups.json", json_bytes({"partition": "corrected UCI validation only",
                        "inputs": inputs, "controls": results}))
        print(f"Saved subgroup metrics for both controls: {reports / 'subgroups.json'}", flush=True)
        if diagnostics_only:
            return results
        x, y = corrected_partition(split, "train", cleaning)
        selection_path = model_dir / "selection.json"
        if selection_path.exists():
            selected = verified_json(selection_path)
            if selected["inputs"] != inputs:
                raise ArtifactError("Feature selection provenance changed")
            trace = selected["trace"]
        else:
            print(f"Selecting ten of {len(choices)} inputs from corrected training labels", flush=True)
            trace = training_selection(x, y, choices, seed)
            write_immutable(selection_path, json_bytes({"inputs": inputs, "trace": trace}))
        if len(trace["features"]) != 10 or len(set(trace["features"])) != 10 or not set(trace["features"]) <= set(choices):
            raise ArtifactError("Invalid corrected feature selection")
        print(f"Reselected ten: {trace['features']}", flush=True)
        sets = {"reselected_10": trace["features"], "expanded_15": choices, "full_21": full}
        train = x.assign(**{TARGET_COLUMN: y})
        for name, features in sets.items():
            path = model_dir / f"{name}.joblib"
            checkpoint = path.with_suffix(".json")
            if checkpoint.exists():
                entry = verified_json(checkpoint)
                if entry["inputs"] != inputs or entry["features"] != features:
                    raise ArtifactError(f"Checkpoint differs for {name}")
                model = load_model(entry, features)
            else:
                if path.exists():
                    raise ArtifactError(f"Existing model lacks checkpoint: {path}")
                print(f"Training {name} on {len(y):,} UCI records", flush=True)
                model = fit_model(train, features, settings, params)
                save_model(path, model)
                entry = {"artifact": artifact_record(path), "features": features, "inputs": inputs,
                         "training_rows": len(y), "fit_partition": "corrected UCI train only"}
                write_immutable(checkpoint, json_bytes(entry))
            results[name] = {"model": entry, **evaluate(model, x_val, y_val, features, schema, settings)}
        for name, result in results.items():
            m = result["metrics"]
            print(name, " ".join(f"{key}={m[key]:.4f}"
                                  for key in ("average_precision", "precision", "recall", "f1", "accuracy")),
                  f"false_positives={m['confusion']['fp']}", flush=True)
    write_plots(reports / "validation_plots", {name: row["metrics"] for name, row in results.items()}, "Corrected UCI validation")
    report = {"experiment": run_id, "partition": "corrected UCI validation only", "state": "exploratory_not_frozen",
              "rows": len(y_val), "prevalence": float(y_val.mean()), "inputs": inputs, "selection": trace, "results": results}
    write_immutable(reports / "validation.json", json_bytes(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="corrected-feature-search-v1")
    parser.add_argument("--diagnostics-only", action="store_true")
    args = parser.parse_args()
    try:
        run(load_config("config/experiment_train.yaml"), args.run_id, diagnostics_only=args.diagnostics_only)
    except (ArtifactError, OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
