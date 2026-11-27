from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diabetes_ai.schema import load_schema
from scripts.boosted_experiment import candidate_questions, select_questions


def test_question_candidates_omit_personal_and_unverified_inputs():
    schema = load_schema(Path(__file__).resolve().parents[1] / "config/questions.yaml")
    candidates = candidate_questions(schema["question_sets"]["full"], schema)
    assert len(candidates) == 14
    assert {"Age", "PhysActivity"} <= set(candidates)
    assert not set(candidates) & {"Income", "Education", "MentHlth", "BMI", "Fruits", "Veggies",
                                  "HvyAlcoholConsump", "Diabetes_binary", "ID"}


def test_selection_is_nested_and_can_find_nonlinear_signal():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.integers(-4, 5, size=(500, 11)), columns=list("abcdefghijk"))
    labels = (frame["a"].abs() >= 3).astype(int).to_numpy()
    with threadpool_limits(limits=1):
        report = select_questions(frame, labels, None, list(frame), 42,
                                  params={"max_iter": 10, "max_leaf_nodes": 7})
    assert report["f5"][0] == "a"
    assert report["f5"] == report["f10"][:5]
    assert report["follow_up"] == report["f10"][5:]
    assert len(set(report["f10"])) == 10
