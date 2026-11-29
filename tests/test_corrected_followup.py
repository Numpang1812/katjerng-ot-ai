import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from diabetes_ai.provenance import ArtifactError
from scripts.corrected_followup import corrected_partition, subgroup_metrics, training_selection


def test_subgroups_share_threshold_and_count_every_row():
    frame = pd.DataFrame({"Age": [1, 4, 5, 8, 9, 13], "Sex": [0, 1, 0, 1, 0, 1]})
    result = subgroup_metrics(frame, np.array([1, 0, 1, 0, 1, 0]), np.array([.2, .6, .6, .2, .5, .5]), .5)
    for dimension in result.values():
        assert sum(row["rows"] for row in dimension.values()) == 6
        assert sum(row["positive_rows"] for row in dimension.values()) == 3
    young = result["age"]["18–39"]
    assert young["recall"] == 0 and young["false_negative_rate"] == 1
    assert young["confusion"] == {"tn": 0, "fp": 1, "fn": 1, "tp": 0}
    assert result["sex"]["male"]["recall"] is None
    assert result["sex"]["female"]["false_positive_rate"] is None


def test_followup_never_reads_the_original_test():
    with pytest.raises(ArtifactError, match="cannot read"):
        corrected_partition({}, "test", {})


def test_search_can_select_nonlinear_signal_from_training():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.integers(-4, 5, (400, 3)), columns=["a", "b", "c"])
    y = (frame["b"].abs() > 2).astype(int).to_numpy()
    with threadpool_limits(limits=1):
        trace = training_selection(frame, y, list(frame), 42, limit=2,
                                   params={"max_iter": 10, "max_leaf_nodes": 7})
    assert trace["features"][0] == "b"
    assert trace["rows"] == 400
