import numpy as np
import pandas as pd

from scripts.brfss2019_experiment import MAPPINGS, SOURCE_TARGET_COUNTS, encode_cdc


def test_cdc_target_and_unknown_answers_are_not_guessed():
    raw = pd.DataFrame({"DIABETE4": [1, 4, 3, 2, 7, 9, np.nan],
                        "GENHLTH": [1, 2, 3, 4, 5, 7, 9],
                        "SEXVAR": [2, 1, 1, 2, 2, 1, 9],
                        "_CHOLCH2": [1, 2, 3, 1, 9, 1, 2]})
    encoded = encode_cdc(raw, ["GenHlth", "Sex", "CholCheck"])
    assert encoded["target"].iloc[:3].tolist() == [1, 1, 0]
    assert encoded["target"].iloc[3:].isna().all()
    assert encoded["Sex"].iloc[:2].tolist() == [0, 1]
    assert encoded["CholCheck"].iloc[:3].tolist() == [1, 0, 0]
    assert pd.isna(encoded.loc[4, "CholCheck"])
    assert encoded.dropna().shape == (3, 4)


def test_cdc_source_count_and_no_direct_diabetes_inputs():
    assert sum(SOURCE_TARGET_COUNTS.values()) == 418268
    assert len(MAPPINGS) == 10
    assert all(not field.startswith("DIAB") for field, _ in MAPPINGS.values())
