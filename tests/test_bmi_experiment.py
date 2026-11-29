from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from diabetes_ai.config import load_config
from diabetes_ai.provenance import ArtifactError
from diabetes_ai.schema import load_schema
from scripts.bmi_experiment import choose_replacement, replace_feature, summarize_validation

ROOT = Path(__file__).resolve().parents[1]


def test_replacement_is_one_for_one_and_keeps_order():
    assert replace_feature(["a", "b", "c"], "b") == ["a", "BMI", "c"]
    with pytest.raises(ArtifactError):
        replace_feature(["BMI", "b"], "b")
    with pytest.raises(ArtifactError):
        replace_feature(["a", "b"], "c")


def test_replacement_tries_each_feature_on_training():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.integers(-4, 5, size=(300, 3)), columns=["a", "b", "BMI"])
    y = ((frame["a"] > 0) == (frame["BMI"] > 0)).astype(int).to_numpy()
    with threadpool_limits(limits=1):
        report = choose_replacement(frame, y, None, ["a", "b"], {"max_iter": 10, "max_leaf_nodes": 7}, 42)
    assert report["fit_partition"] == "train_only"
    assert [row["removed"] for row in report["candidates"]] == ["a", "b"]
    assert report["winner"]["features"] == ["a", "BMI"]
    assert all(len(row["fold_ap"]) == 3 for row in report["candidates"])


def test_validation_reports_missing_fifty_percent_precision_and_unknown_bmi_prompt_cost():
    config = load_config(ROOT / "config/experiment_train.yaml")
    schema = load_schema(ROOT / "config/questions.yaml")
    report = summarize_validation(np.array([0, 0, 0, 1]), np.array([.6, .6, .6, .6]),
                                  ["BMI"], schema, config.as_dict())
    assert report["highest_recall_at_precision_ge_0_50"] is None
    assert report["metrics"]["actual_prompts"] is None
    assert report["metrics"]["f1"] == pytest.approx(.4)
    assert report["metrics"]["accuracy"] == pytest.approx(.25)
