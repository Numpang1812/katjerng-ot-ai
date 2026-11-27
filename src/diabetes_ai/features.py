"""Training-only forward selection of one ordered questionnaire for both families."""

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .partitions import cv_indices, load_split, read_partition, split_path
from .provenance import (ArtifactError, artifact_record, code_hash, json_bytes, run_directory,
                         verified_json, write_immutable)
from .schema import eligible_question_features


def selection_inputs(config, settings):
    root = Path.cwd()
    code = root / "src/diabetes_ai"
    return {
        "configuration_sha256": config.sha256,
        "configuration_source_sha256": config.source_sha256,
        "split": artifact_record(split_path(settings)),
        "code_sha256": code_hash(code / name for name in ("features.py", "partitions.py", "schema.py")),
    }


def validate_selection(result, settings, manifest, schema):
    sets = result["sets"]
    ten = sets["f10"]
    if (sets["full"] != manifest["modeling_features"] or len(ten) != 10 or len(set(ten)) != 10
            or sets["f5"] != ten[:5] or sets["follow_up"] != ten[5:]
            or not set(ten) <= set(sets["full"]) & set(eligible_question_features(schema))):
        raise ArtifactError("Invalid selection: require ten distinct verified features and exact ordered F5/follow-up")
    for name in ("f5", "f10", "follow_up"):
        configured = settings["feature_subsets"][name]
        if configured is not None and configured != sets[name]:
            raise ArtifactError(f"Configured {name} disagrees with training-only selection")


def load_selection(config, manifest, schema):
    settings = config.as_dict()
    path = run_directory(settings) / "feature_selection.json"
    result = verified_json(path)
    if result["inputs"] != selection_inputs(config, settings):
        raise ArtifactError("Feature selection provenance differs; use a new experiment ID")
    validate_selection(result, settings, manifest, schema)
    return result, artifact_record(path)


def forward_order(frame, labels, groups, candidates, seed):
    # Limit search cost without subsampling either final model fitting or calibration.
    if groups is None and len(labels) > 40000:
        rows, _ = train_test_split(np.arange(len(labels)), train_size=40000,
                                   stratify=labels, random_state=seed)
        frame, labels = frame.iloc[np.sort(rows)], labels[np.sort(rows)]
    folds = cv_indices(frame, labels, groups, 3, seed)
    estimator = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, max_iter=500))
    chosen, steps = [], []
    with threadpool_limits(limits=1):
        for _ in range(10):
            scores = {
                name: float(cross_val_score(estimator, frame[chosen + [name]], labels, cv=folds,
                                            scoring="average_precision", error_score="raise").mean())
                for name in candidates if name not in chosen
            }
            winner = max(scores, key=scores.get)  # Audited column order breaks ties.
            chosen.append(winner)
            steps.append({"selected": winner, "mean_cv_ap_by_candidate": scores})
    return chosen, steps, len(labels)


def select_features(config):
    settings = config.as_dict()
    manifest, schema = load_split(config)
    path = run_directory(settings) / "feature_selection.json"
    if path.exists():
        result, _ = load_selection(config, manifest, schema)
    else:
        candidates = [name for name in manifest["modeling_features"] if name in eligible_question_features(schema)]
        if len(candidates) < 10:
            raise ArtifactError("At least ten audited questionnaire features are required")
        frame, labels, groups = read_partition(manifest, "train")
        order, steps, rows = forward_order(frame, labels, groups, candidates, settings["seed"])
        result = {
            "inputs": selection_inputs(config, settings), "fit_partition": "train_only",
            "method": "greedy forward selection, mean 3-fold logistic regression AP, audited order breaks ties",
            "selection_rows": rows, "candidates": candidates, "steps": steps,
            "sets": {"full": manifest["modeling_features"], "f5": order[:5], "f10": order, "follow_up": order[5:]},
        }
        validate_selection(result, settings, manifest, schema)
        write_immutable(path, json_bytes(result))
        write_immutable(run_directory(settings, "reports") / "feature_selection.json", json_bytes(result))
    print(f"Selected F5: {result['sets']['f5']}")
    print(f"Follow-up: {result['sets']['follow_up']}")
    return result
