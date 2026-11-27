import numpy as np
import pandas as pd

from diabetes_ai.partitions import cv_indices
from diabetes_ai.provenance import artifact_record
from diabetes_ai.training import load_model, probabilities, save_model
from scripts.adam_experiment import OPTIMIZER, fit


def test_adam_fit_calibration_and_model_round_trip(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"])
    labels = (frame["a"] + 0.2 * frame["b"] > 0).astype(int).to_numpy()
    folds = cv_indices(frame, labels, None, 3, 42)
    model, trace = fit(frame, labels, folds, folds, 42, "sigmoid",
                       grid=({"hidden_layer_sizes": [8], "alpha": 0.001},),
                       optimizer={**OPTIMIZER, "max_iter": 2, "batch_size": 32})
    assert trace["refit_epochs"] == 2
    assert trace["epoch_cap_warnings"] > 0
    assert len(trace["winner"]["fold_ap"]) == 3
    assert model.calibrated_classifiers_[0].estimator[-1].solver == "adam"
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "adam.joblib"
    save_model(path, model)
    loaded = load_model({"artifact": artifact_record(path)}, list(frame))
    scores = probabilities(loaded, frame, list(frame))
    np.testing.assert_allclose(scores, probabilities(model, frame, list(frame)))
    assert ((scores >= 0) & (scores <= 1)).all()
