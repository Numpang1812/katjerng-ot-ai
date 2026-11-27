"""Train an Adam-optimized MLP challenger on the original fixed feature sets."""

import argparse
import warnings
from pathlib import Path

from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from diabetes_ai.config import load_config
from diabetes_ai.partitions import cv_indices, load_split, read_partition, split_path
from diabetes_ai.policy import pick_threshold
from diabetes_ai.provenance import (ArtifactError, artifact_record, checked_artifact, code_hash,
                                    environment_versions, json_bytes, run_directory, verified_json, write_immutable)
from diabetes_ai.scoring import prompt_cost, summarize, write_plots
from diabetes_ai.training import load_model, load_training, probabilities, save_model

GRID = (
    {"hidden_layer_sizes": [32], "alpha": 0.001},
    {"hidden_layer_sizes": [64, 32], "alpha": 0.001},
)
OPTIMIZER = {
    "solver": "adam", "activation": "relu", "learning_rate_init": 0.001, "batch_size": 512,
    "max_iter": 40, "n_iter_no_change": 5, "tol": 0.0003, "early_stopping": False,
}


def estimator(params, seed, optimizer=OPTIMIZER):
    return make_pipeline(StandardScaler(), MLPClassifier(random_state=seed, **optimizer, **params))


def fit(frame, labels, folds, calibration_folds, seed, method, *, grid=GRID, optimizer=OPTIMIZER):
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        scores = []
        for params in grid:
            values = cross_val_score(estimator(params, seed, optimizer), frame, labels, cv=folds,
                                     scoring="average_precision", error_score="raise")
            scores.append({"hyperparameters": params, "fold_ap": values.tolist(), "mean_ap": float(values.mean())})
        winner = max(scores, key=lambda item: item["mean_ap"])
        model = CalibratedClassifierCV(estimator(winner["hyperparameters"], seed, optimizer),
                                       cv=calibration_folds, method=method, ensemble=False)
        model.fit(frame, labels)
    for warning in caught:
        if not issubclass(warning.category, ConvergenceWarning):
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    refit = model.calibrated_classifiers_[0].estimator[-1]
    return model, {"winner": winner, "search": scores, "refit_epochs": refit.n_iter_,
                   "epoch_cap_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught)}


def run(config, run_id):
    settings = config.as_dict()
    manifest, schema = load_split(config)
    baseline, baseline_path = load_training(config, manifest, schema)
    validation_path = run_directory(settings, "reports") / "validation.json"
    validation_reference = verified_json(validation_path)
    if validation_reference["training"] != artifact_record(baseline_path):
        raise ArtifactError("Baseline validation report does not match the verified training artifacts")
    directories = {kind: run_directory({**settings, "experiment_id": run_id}, kind) for kind in ("models", "reports")}
    if run_id == settings["experiment_id"]:
        raise ArtifactError("Adam requires a separate experiment ID")
    paths = directories["models"]
    output = directories["reports"]
    models = {}
    root = Path.cwd()
    dependencies = [Path(__file__).resolve(), *sorted((root / "src/diabetes_ai").glob("*.py"))]
    options = settings["training"]
    inputs = {
        "baseline_training": artifact_record(baseline_path), "baseline_validation": artifact_record(validation_path),
        "split": artifact_record(split_path(settings)), "configuration": artifact_record(config.path),
        "configuration_sha256": config.sha256, "code_sha256": code_hash(dependencies),
        "versions": environment_versions(), "seed": settings["seed"], "optimizer": OPTIMIZER,
        "hyperparameter_grid": list(GRID), "cv_folds": options["cv_folds"], "calibration": options["calibration"],
    }
    paths.mkdir(parents=True, exist_ok=True)
    write_immutable(paths / "inputs.json", json_bytes(inputs))
    training = None
    for name in options["sets"]:
        model_path = paths / f"adam_{name}.joblib"
        checkpoint_path = model_path.with_suffix(".json")
        if checkpoint_path.exists():
            checkpoint = verified_json(checkpoint_path)
            if checkpoint["inputs"] != inputs or checkpoint["features"] != baseline["sets"][name]:
                raise ArtifactError(f"Adam checkpoint differs from verified run inputs: {checkpoint_path}")
            checked_artifact(checkpoint["artifact"], root)
            print(f"Verified existing Adam {name} model", flush=True)
        else:
            if model_path.exists():
                raise ArtifactError(f"Model has no verified checkpoint: {model_path}; use a new run ID")
            if training is None:
                training = read_partition(manifest, "train")
                frame, labels, groups = training
                folds = cv_indices(frame, labels, groups, options["cv_folds"], settings["seed"])
                calibration_folds = cv_indices(frame, labels, groups, options["calibration"]["cv_folds"], settings["seed"])
            print(f"Training Adam {name} ({len(labels)} rows)", flush=True)
            features = baseline["sets"][name]
            model, search = fit(frame[features], labels, folds, calibration_folds, settings["seed"],
                                options["calibration"]["method"])
            save_model(model_path, model)
            checkpoint = {"artifact": artifact_record(model_path), "inputs": inputs, "features": features,
                          "fit_partition": "train_only", "training_rows": len(labels), **search}
            write_immutable(checkpoint_path, json_bytes(checkpoint))
            print(f"Saved Adam {name}; train-CV AP={search['winner']['mean_ap']:.4f}", flush=True)
        models[name] = checkpoint
    x_val, y_val, _ = read_partition(manifest, "validation")
    results = {}
    choices = {"full": "full_reference", "f5": "fixed_five", "f10": "fixed_ten"}
    for name, entry in models.items():
        features = entry["features"]
        p = probabilities(load_model(entry, features), x_val, features)
        cut = pick_threshold(y_val, p, settings["selection"]["fixed_threshold"])
        observed = summarize(y_val, p, p >= cut["threshold"], len(features), prompt_cost(schema, features),
                             settings["evaluation"]["reliability_bins"])
        reference = validation_reference["family_choices"][choices[name]]
        reference_ap = validation_reference["fixed"][reference]["average_precision"]
        results[name] = {"model": entry, "threshold": cut, "metrics": observed, "baseline": reference,
                         "baseline_average_precision": reference_ap,
                         "average_precision_difference": observed["average_precision"] - reference_ap}
        print(f"Validation {name}: Adam AP={observed['average_precision']:.4f}; "
              f"{reference} AP={reference_ap:.4f}; precision={observed['precision']:.4f}; "
              f"recall={observed['recall']:.4f}")
    write_plots(output / "validation_plots", {key: row["metrics"] for key, row in results.items()}, "Adam validation")
    report = {"experiment_id": run_id, "partition": "validation", "rows": len(y_val),
              "prevalence": float(y_val.mean()), "inputs": inputs, "results": results}
    write_immutable(output / "validation.json", json_bytes(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/experiment_train.yaml")
    parser.add_argument("--run-id", default="adam-v1")
    args = parser.parse_args()
    try:
        run(load_config(args.config), args.run_id)
    except (ArtifactError, OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
