"""Fit and persist six train-only calibrated fixed pipelines."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .features import load_selection
from .partitions import cv_indices, load_split, read_partition
from .provenance import (ArtifactError, artifact_record, checked_artifact, code_hash, environment_versions,
                         json_bytes, run_directory, verified_json, write_immutable)


def model_keys(settings):
    return [f"{family}/{name}" for name in settings["training"]["sets"]
            for family in settings["training"]["families"]]


def make_estimator(family, params, seed, jobs):
    if family == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed, **params))
    return make_pipeline(RandomForestClassifier(random_state=seed, n_jobs=jobs, **params))


def fit_candidate(family, frame, labels, search_folds, calibration_folds, settings):
    options = settings["training"]
    seed = settings["seed"]
    jobs = options["n_jobs"]
    grid = list(ParameterGrid(options["parameter_grid"][family]))[:options["search_budget"][family]]
    scores = []
    with threadpool_limits(limits=1):
        for params in grid:
            estimator = make_estimator(family, params, seed, jobs)
            fold_scores = cross_val_score(estimator, frame, labels, cv=search_folds,
                                          scoring="average_precision", error_score="raise")
            scores.append({"hyperparameters": params, "fold_ap": fold_scores.tolist(), "mean_ap": float(fold_scores.mean())})
        winner = max(scores, key=lambda item: item["mean_ap"])
        model = CalibratedClassifierCV(make_estimator(family, winner["hyperparameters"], seed, jobs),
                                       cv=calibration_folds, method=options["calibration"]["method"], ensemble=False)
        model.fit(frame, labels)
    return model, winner, scores


def save_model(path, model):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        joblib.dump(model, temp, compress=3)
        try:
            os.link(temp, path)
        except FileExistsError as error:
            raise ArtifactError(f"Refusing to overwrite model: {path}") from error
    finally:
        temp.unlink(missing_ok=True)


def training_inputs(config, selection_record):
    base = Path.cwd() / "src/diabetes_ai"
    return {
        "configuration_sha256": config.sha256, "configuration_source_sha256": config.source_sha256,
        "selection": selection_record, "versions": environment_versions(),
        "code_sha256": code_hash(base / name for name in ("training.py", "partitions.py", "features.py", "schema.py")),
    }


def verify_model_entry(key, result, expected):
    family, name = key.split("/")
    model = result["model"]
    if result["inputs"] != expected or model["family"] != family or model["feature_set"] != name:
        raise ArtifactError(f"Training checkpoint mismatch for {key}; use a new experiment ID")
    checked_artifact(model["artifact"], Path.cwd())
    return model


def load_training(config, split, schema):
    settings = config.as_dict()
    selection, record = load_selection(config, split, schema)
    expected = training_inputs(config, record)
    directory = run_directory(settings)
    manifest_path = directory / "training_manifest.json"
    manifest = verified_json(manifest_path)
    if (manifest["inputs"] != expected or manifest["fit_partition"] != "train_only"
            or manifest["sets"] != selection["sets"] or set(manifest["models"]) != set(model_keys(settings))):
        raise ArtifactError("Training manifest differs from verified run inputs")
    for key in model_keys(settings):
        checkpoint = verified_json(checked_artifact(manifest["checkpoints"][key], Path.cwd()))
        if verify_model_entry(key, checkpoint, expected) != manifest["models"][key]:
            raise ArtifactError(f"Training checkpoint differs from manifest for {key}")
    return manifest, manifest_path


def load_model(entry, features):
    # Joblib is not a sandbox. Only call with verified, locally generated records.
    model = joblib.load(checked_artifact(entry["artifact"], Path.cwd()))
    if list(model.feature_names_in_) != features or model.classes_.tolist() != [0, 1]:
        raise ArtifactError("Fitted model feature order/classes differ from the experiment contract")
    return model


def probabilities(model, frame, features):
    return model.predict_proba(frame[features])[:, 1]


def train(config):
    settings = config.as_dict()
    split, schema = load_split(config)
    selection, record = load_selection(config, split, schema)
    inputs = training_inputs(config, record)
    directory = run_directory(settings)
    if (directory / "training_manifest.json").exists():
        manifest, _ = load_training(config, split, schema)
        print(f"Verified six existing trained models: {directory}")
        return manifest
    frame, labels, groups = read_partition(split, "train")
    options = settings["training"]
    folds = cv_indices(frame, labels, groups, options["cv_folds"], settings["seed"])
    calibration_folds = cv_indices(frame, labels, groups, options["calibration"]["cv_folds"], settings["seed"])
    models, checkpoints = {}, {}
    for key in model_keys(settings):
        family, name = key.split("/")
        path = directory / f"{family}_{name}.joblib"
        checkpoint = path.with_suffix(".json")
        if checkpoint.exists():
            models[key] = verify_model_entry(key, verified_json(checkpoint), inputs)
            print(f"Reused {key}", flush=True)
        else:
            if path.exists():
                raise ArtifactError(f"Model has no verified checkpoint: {path}; preserve it and use a new experiment ID")
            print(f"Training {key} ({len(labels)} rows)", flush=True)
            model, winner, scores = fit_candidate(family, frame[selection["sets"][name]], labels,
                                                  folds, calibration_folds, settings)
            save_model(path, model)
            models[key] = {"artifact": artifact_record(path), "family": family, "feature_set": name,
                           "hyperparameters": winner["hyperparameters"], "training_cv_average_precision": winner["mean_ap"]}
            write_immutable(checkpoint, json_bytes({"inputs": inputs, "model": models[key], "search": scores}))
            print(f"Saved {key}; train-CV AP={winner['mean_ap']:.4f}", flush=True)
        checkpoints[key] = artifact_record(checkpoint)
    manifest = {"inputs": inputs, "fit_partition": "train_only", "sets": selection["sets"],
                "models": models, "checkpoints": checkpoints, "training_rows": len(labels),
                "calibration": {**options["calibration"], "grouping_strategy":
                                "stratified_group_cv" if groups is not None else "stratified_cv"}}
    write_immutable(directory / "training_manifest.json", json_bytes(manifest))
    write_immutable(run_directory(settings, "reports") / "training.json", json_bytes(manifest))
    print(f"Six fixed, calibrated models saved: {directory}")
    return manifest
