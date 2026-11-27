from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from diabetes_ai.config import load_config
from diabetes_ai.features import forward_order
from diabetes_ai.inference import predict_adaptive
from diabetes_ai.partitions import cv_indices, read_partition
from diabetes_ai.policy import pick_threshold, search_routing
from diabetes_ai.provenance import ArtifactError
from diabetes_ai.routing import apply_route
from diabetes_ai.schema import eligible_question_features, load_schema
from diabetes_ai.scoring import calibration_bins, summarize
from diabetes_ai.training import fit_candidate, probabilities

ROOT = Path(__file__).resolve().parents[1]


def fixture_frame():
    rng = np.random.default_rng(42)
    features = pd.DataFrame(rng.integers(0, 2, (420, 11)), columns=list("abcdefghijk"))
    labels = features["a"].to_numpy().copy()
    labels[::5] ^= 1
    return features, labels


def test_selection_is_nested_and_deterministic():
    features, labels = fixture_frame()
    order, _, rows = forward_order(features, labels, None, list(features), 42)
    again, _, _ = forward_order(features, labels, None, list(features), 42)
    assert order == again and order[0] == "a"
    assert rows == len(labels) and len(set(order)) == 10


@pytest.mark.parametrize("family", ["logistic_regression", "random_forest"])
def test_calibrated_models_and_group_isolation(family):
    features, labels = fixture_frame()
    groups = np.repeat(np.arange(140), 3)
    folds = cv_indices(features, labels, groups, 3, 42)
    for fit, held in folds:
        assert not set(groups[fit]) & set(groups[held])
    settings = load_config(ROOT / "config/experiment_train.yaml").as_dict()
    settings["training"]["search_budget"][family] = 1
    settings["training"]["n_jobs"] = 1
    settings["training"]["parameter_grid"]["random_forest"]["n_estimators"] = [4]
    model, winner, search = fit_candidate(family, features, labels, folds, folds, settings)
    assert winner == search[0] and len(winner["fold_ap"]) == 3
    assert np.all((probabilities(model, features, list(features)) >= 0)
                  & (probabilities(model, features, list(features)) <= 1))


def test_test_partition_refuses_access_without_freeze():
    with pytest.raises(ArtifactError, match="verified freeze"):
        read_partition({}, "test")


def test_threshold_precision_tie_and_ten_question_routing():
    y = np.array([0, 1, 0, 1])
    p5 = np.array([0.1, 0.4, 0.6, 0.9])
    p10 = np.array([0.1, 0.9, 0.1, 0.9])
    selected = pick_threshold(y, p5, {"candidate_count": 11, "recall_floor": 1.0})
    assert selected["threshold"] == pytest.approx(0.4)
    score, decision, follow = apply_route(p5, p10, {"L": .4, "U": .6, "t5": .5, "t10": .5})
    assert follow.tolist() == [False, True, True, False]
    assert decision.tolist() == y.tolist()
    metrics = summarize(y, score, decision, np.where(follow, 10, 5), np.where(follow, 11, 6), 10)
    assert metrics["average_precision"] == average_precision_score(y, score) == 1
    assert metrics["feature_questions"]["mean"] == 7.5
    assert metrics["actual_prompts"]["mean"] == 8.5
    assert metrics["confusion"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert calibration_bins([0, 1], [0, 1], 10)[9]["rows"] == 1


def test_routing_reports_infeasible_constraints():
    settings = load_config(ROOT / "config/experiment_train.yaml").as_dict()
    p = np.array([.1, .1, .1, .1])
    winner, candidates = search_routing(np.array([0, 1, 0, 1]), p, p, .5, .5, .8, .75, settings)
    assert winner is None and len(candidates) == 231


class ConstantModel:
    def __init__(self, score):
        self.score = score
        self.calls = 0

    def predict_proba(self, frame):
        self.calls += 1
        return np.tile([1 - self.score, self.score], (len(frame), 1))


def test_inference_never_guesses_and_uses_exact_branch():
    schema = load_schema(ROOT / "config/questions.yaml")
    order = eligible_question_features(schema)[:10]
    sets = {"f5": order[:5], "f10": order, "follow_up": order[5:]}
    by_name = {q["feature_name"]: q for q in schema["features"]}
    answers = {name: by_name[name]["allowed_codes"][0] for name in order}
    policy = {"L": .4, "U": .6, "t5": .5, "t10": .5}
    initial, follow = ConstantModel(.4), ConstantModel(.9)
    assert predict_adaptive({}, schema, sets, policy, initial, follow)["status"] == "incomplete"
    assert initial.calls == 0
    five = {name: answers[name] for name in order[:5]}
    assert predict_adaptive(five, schema, sets, policy, initial, follow)["status"] == "incomplete"
    assert predict_adaptive(five, schema, sets, policy, initial, follow,
                            request_follow_up=True)["status"] == "needs_follow_up"
    assert follow.calls == 0
    assert predict_adaptive(answers, schema, sets, policy, initial, follow)["feature_questions"] == 10
    assert predict_adaptive(five, schema, sets, policy, ConstantModel(.8), follow)["feature_questions"] == 5
    assert follow.calls == 1
