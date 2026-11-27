"""Compare boosted trees, less-intrusive questions, and offline BMI ablation."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from threadpoolctl import threadpool_limits

from diabetes_ai.config import load_config
from diabetes_ai.partitions import cv_indices, load_split, read_partition, split_path
from diabetes_ai.policy import pick_threshold, search_routing
from diabetes_ai.provenance import (ArtifactError, artifact_record, checked_artifact, code_hash,
                                    environment_versions, json_bytes, run_directory, verified_json, write_immutable)
from diabetes_ai.schema import eligible_question_features
from diabetes_ai.scoring import prompt_cost, summarize, write_plots
from diabetes_ai.training import load_model, load_training, probabilities, save_model

EXCLUDED = ("Income", "Education", "MentHlth")
SELECTION_ROWS = 20000
SELECTION_PARAMS = {"max_iter": 50, "max_leaf_nodes": 15, "min_samples_leaf": 40}
GRID = (
    {"max_iter": 100, "max_leaf_nodes": 15, "min_samples_leaf": 40},
    {"max_iter": 150, "max_leaf_nodes": 31, "min_samples_leaf": 40},
)


def estimator(seed, params):
    return HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **params)


def candidate_questions(full, schema):
    eligible = set(eligible_question_features(schema))
    return [name for name in full if name in eligible and name not in EXCLUDED]


def select_questions(frame, labels, groups, candidates, seed, *, limit=10, params=None):
    if len(set(candidates)) != len(candidates) or len(candidates) < limit:
        raise ArtifactError("Insufficient distinct eligible question candidates")
    if groups is None and len(labels) > SELECTION_ROWS:
        rows, _ = train_test_split(np.arange(len(labels)), train_size=SELECTION_ROWS, stratify=labels,
                                   random_state=seed)
        rows = np.sort(rows)
        frame, labels = frame.iloc[rows], labels[rows]
    folds = cv_indices(frame, labels, groups, 3, seed)
    order, trace = [], []
    for _ in range(limit):
        scores = {}
        for name in candidates:
            if name not in order:
                scores[name] = float(cross_val_score(estimator(seed, params or SELECTION_PARAMS),
                                                     frame[order + [name]], labels, cv=folds,
                                                     scoring="average_precision", error_score="raise").mean())
        winner = max(scores, key=scores.get)
        order.append(winner)
        trace.append({"winner": winner, "candidate_mean_ap": scores})
    return {"f5": order[:5], "f10": order, "follow_up": order[5:],
            "trace": trace, "rows": len(labels), "fit_partition": "train_only"}


def train_model(frame, labels, folds, calibration_folds, seed, method):
    results = []
    for params in GRID:
        scores = cross_val_score(estimator(seed, params), frame, labels, cv=folds,
                                 scoring="average_precision", error_score="raise")
        results.append({"parameters": params, "fold_ap": scores.tolist(), "mean_ap": float(scores.mean())})
    winner = max(results, key=lambda item: item["mean_ap"])
    model = CalibratedClassifierCV(estimator(seed, winner["parameters"]), cv=calibration_folds,
                                   method=method, ensemble=False)
    return model.fit(frame, labels), {"winner": winner, "search": results}


def verified_checkpoint(path, inputs, features):
    record = verified_json(path)
    if record["inputs"] != inputs or record["features"] != features:
        raise ArtifactError(f"Checkpoint inputs differ: {path}")
    checked_artifact(record["artifact"], Path.cwd())
    return record


def run(config, run_id):
    settings = config.as_dict()
    if run_id == settings["experiment_id"]:
        raise ArtifactError("Use a separate experiment ID")
    split, schema = load_split(config)
    baseline, baseline_path = load_training(config, split, schema)
    reference_path = run_directory(settings, "reports") / "validation.json"
    reference = verified_json(reference_path)
    if reference["training"] != artifact_record(baseline_path):
        raise ArtifactError("Validation report does not match baseline")
    root = Path.cwd()
    paths = {kind: run_directory({**settings, "experiment_id": run_id}, kind) for kind in ("models", "reports")}
    options, seed = settings["training"], settings["seed"]
    inputs = {
        "baseline_training": artifact_record(baseline_path), "baseline_validation": artifact_record(reference_path),
        "configuration": artifact_record(config.path), "configuration_sha256": config.sha256,
        "split": artifact_record(split_path(settings)), "questions": split["questions"],
        "code_sha256": code_hash([Path(__file__).resolve(), *sorted((root / "src/diabetes_ai").glob("*.py"))]),
        "versions": environment_versions(), "seed": seed, "method": "histogram gradient boosting",
        "selection": {"cv_folds": 3, "stratified_sample_size": SELECTION_ROWS, "parameters": SELECTION_PARAMS,
                      "excluded": list(EXCLUDED)},
        "grid": list(GRID), "cv_folds": options["cv_folds"], "calibration": options["calibration"],
    }
    model_dir, report_dir = paths["models"], paths["reports"]
    write_immutable(model_dir / "inputs.json", json_bytes(inputs))
    frame, labels, groups = read_partition(split, "train")
    full = baseline["sets"]["full"]
    verified = [name for name in full if name in eligible_question_features(schema)]
    candidates = candidate_questions(full, schema)
    selection_path = model_dir / "selection.json"
    folds = cv_indices(frame, labels, groups, options["cv_folds"], seed)
    calibration_folds = cv_indices(frame, labels, groups, options["calibration"]["cv_folds"], seed)
    with threadpool_limits(limits=1):
        if selection_path.exists():
            saved = verified_json(selection_path)
            selection = saved["selection"]
            order = selection["f10"]
            if (saved["inputs"] != inputs or len(order) != 10 or len(set(order)) != 10
                    or not set(order) <= set(candidates) or selection["f5"] != order[:5]
                    or selection["follow_up"] != order[5:]):
                raise ArtifactError("Saved selection does not match the run contract")
        else:
            print(f"Selecting from {len(candidates)} eligible questionnaire inputs", flush=True)
            selection = select_questions(frame, labels, groups, candidates, seed)
            write_immutable(selection_path, json_bytes({"inputs": inputs, "selection": selection}))
        print(f"New F5: {selection['f5']}; follow-up: {selection['follow_up']}", flush=True)
        sets = {"full": full, "without_bmi": [name for name in full if name != "BMI"], "verified_only": verified,
                "original_f5": baseline["sets"]["f5"], "original_f10": baseline["sets"]["f10"],
                "new_f5": selection["f5"], "new_f10": selection["f10"]}
        models = {}
        for name, features in sets.items():
            model_path = model_dir / f"boosted_{name}.joblib"
            checkpoint = model_path.with_suffix(".json")
            if checkpoint.exists():
                models[name] = verified_checkpoint(checkpoint, inputs, features)
            else:
                if model_path.exists():
                    raise ArtifactError(f"Existing model lacks checkpoint: {model_path}; use a new run ID")
                print(f"Training {name} ({len(labels)} rows)", flush=True)
                model, trace = train_model(frame[features], labels, folds, calibration_folds, seed,
                                           options["calibration"]["method"])
                save_model(model_path, model)
                models[name] = {"inputs": inputs, "artifact": artifact_record(model_path), "features": features,
                                "training_rows": len(labels), "fit_partition": "train_only", **trace}
                write_immutable(checkpoint, json_bytes(models[name]))
        x, y, _ = read_partition(split, "validation")
        fixed, scores, thresholds = {}, {}, {}
        for name, entry in models.items():
            features = entry["features"]
            p = scores[name] = probabilities(load_model(entry, features), x, features)
            cut = thresholds[name] = pick_threshold(y, p, settings["selection"]["fixed_threshold"])
            result = fixed[name] = summarize(y, p, p >= cut["threshold"], len(features), prompt_cost(schema, features),
                                             settings["evaluation"]["reliability_bins"])
            print(f"Validation {name}: AP={result['average_precision']:.4f}; precision={result['precision']:.4f}; "
                  f"recall={result['recall']:.4f}", flush=True)
    reference_key = reference["family_choices"]["full_reference"]
    full_ap = max(reference["fixed"][reference_key]["average_precision"], fixed["full"]["average_precision"])
    routes = {}
    for prefix in ("original", "new"):
        five, ten = f"{prefix}_f5", f"{prefix}_f10"
        winner, candidates = search_routing(y, scores[five], scores[ten], thresholds[five]["threshold"],
                                           thresholds[ten]["threshold"], full_ap, fixed[ten]["recall"], settings)
        routes[prefix] = {"feasible": winner is not None, "winner": winner, "candidates": candidates}
    report = {"experiment_id": run_id, "partition": "validation", "rows": len(y), "prevalence": float(y.mean()),
              "inputs": inputs, "selection": selection, "models": models, "fixed": fixed, "thresholds": thresholds,
              "baseline_family_choices": reference["family_choices"],
              "baseline_fixed": reference["fixed"], "routing_full_reference_ap": full_ap,
              "routing": routes, "state": "exploratory_not_frozen"}
    write_plots(report_dir / "validation_plots", fixed, "Boosted validation")
    write_immutable(report_dir / "validation.json", json_bytes(report))
    print(f"Validation written to {report_dir}; no freeze or test access")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/experiment_train.yaml")
    parser.add_argument("--run-id", default="boosted-low-intrusion-v1")
    args = parser.parse_args()
    try:
        run(load_config(args.config), args.run_id)
    except (ArtifactError, OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
