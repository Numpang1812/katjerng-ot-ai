import json

import numpy as np
import pandas as pd
import pytest

from diabetes_ai.provenance import ArtifactError, json_bytes
from scripts.harmonized_bmi_experiment import TARGET_COLUMN, code_manifest, encode_cdc, partition_frame, verify_uci_labels


def test_alignment_recovers_prediabetes_as_positive_and_rejects_shuffled_rows():
    raw = pd.DataFrame({"ID": [0, 1, 2], "Diabetes_binary": [0, 0, 1], "BMI": [22, 25, 33]})
    three = pd.DataFrame({"Diabetes_012": [0, 1, 2], "BMI": [22, 25, 33]})
    labels, crosswalk = verify_uci_labels(raw, three, ["BMI"])
    assert labels.tolist() == [0, 1, 1]
    assert crosswalk["1"] == {"old_label": 0, "rows": 1}
    with pytest.raises(ArtifactError, match="do not exactly match"):
        verify_uci_labels(raw, three.iloc[::-1], ["BMI"])


def test_cdc_uses_same_target_and_rounds_bmi_without_guessing():
    raw = pd.DataFrame({"DIABETE4": [1, 2, 3, 4, 7, 9, np.nan, 1, 3],
                        "_BMI5": [2549, 2550, 2650, 2965, 2300, np.nan, 0, 2550.5, np.inf],
                        "TOLDHI2": [1, 2, 7, 2, 9, 2, 2, 1, 1]})
    result = encode_cdc(raw, ["BMI", "HighChol"])
    assert result[TARGET_COLUMN][:4].tolist() == [1, 0, 0, 1]
    assert result[TARGET_COLUMN][4:7].isna().all()
    assert result["BMI"][:4].tolist() == [25, 26, 26, 30]
    assert result["BMI"][5:].isna().all()
    assert pd.isna(result["HighChol"].iloc[2])


def test_harmonized_experiment_cannot_read_test_partition():
    with pytest.raises(ArtifactError, match="cannot read the test"):
        partition_frame({}, "test", [], [])


def test_code_manifest_keeps_byte_order_on_json_round_trip():
    codes = code_manifest({2: 0, 10: 1})
    assert json_bytes(json.loads(json_bytes(codes))) == json_bytes(codes)
