import numpy as np
import pytest

from diabetes_ai.provenance import ArtifactError, json_bytes
from diabetes_ai.schema import load_schema
from scripts import harmonized_bmi_test as final


def test_evaluation_without_freeze_never_reads_rows(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("test access or validation verification happened before freeze")

    monkeypatch.setattr(final, "read_corrected_test", unexpected)
    monkeypatch.setattr(final, "freeze_spec", unexpected)
    with pytest.raises(ArtifactError, match="no test data was opened"):
        final.evaluate(None, {}, {}, tmp_path / "missing.json", tmp_path)


def test_changed_validation_threshold_is_rejected(tmp_path):
    path = tmp_path / "frozen.json"
    fixed = {"models": {"pooled": {"threshold": .2}}}
    path.write_bytes(json_bytes({**fixed, "frozen_at_utc": "2026-11-29T00:00:00+00:00"}))
    assert final.verify_freeze(path, fixed)["models"]["pooled"]["threshold"] == .2
    with pytest.raises(ArtifactError, match="Freeze differs"):
        final.verify_freeze(path, {"models": {"pooled": {"threshold": .3}}})


def test_metrics_use_the_given_threshold_without_tuning():
    metrics = final.score_fixed(np.array([0, 1, 0, 1]), np.array([.4, .4, .1, .8]),
                                .4, ["BMI"], load_schema(), 10)
    assert metrics["confusion"] == {"tn": 1, "fp": 1, "fn": 0, "tp": 2}
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["accuracy"] == pytest.approx(.75)
    assert metrics["f1"] == pytest.approx(.8)
    assert metrics["actual_prompts"] is None
