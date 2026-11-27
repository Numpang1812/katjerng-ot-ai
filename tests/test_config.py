import copy
from pathlib import Path

import pytest
import yaml

from diabetes_ai.config import ConfigurationError, load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_config(ROOT / "config/experiment.yaml").as_dict()


def test_default_config_is_valid_and_questionnaire_subsets_unset(config):
    validate_config(config)
    assert config["dataset"]["id"] == 891
    assert config["seed"] == 42
    assert len(config["feature_subsets"]["full"]) == 21
    assert all(config["feature_subsets"][name] is None for name in ("f5", "f10", "follow_up"))


@pytest.mark.parametrize("path,value", [
    (("seed",), True), (("split", "train"), .8),
    (("policy", "max_routing_candidates"), 10),
    (("training", "cv_folds"), 1), (("training", "cv_folds"), 5.0),
    (("proposal_targets", "minimum_recall"), float("nan")),
    (("engineering_recommendation", "adaptive_recall_margin_vs_fixed_ten"), -1),
    (("evaluation", "pr_auc_summary"), "trapezoidal_auc"),
    (("training", "calibration", "fit_partition"), "validation"),
    (("dataset", "repeated_respondents_confirmed"), True),
])
def test_unsafe_configs_rejected(config, path, value):
    cursor = config
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value
    with pytest.raises(ConfigurationError):
        validate_config(config)


def test_typo_unknown_field_rejected(config):
    config["proposal_targets"]["minimum_recal"] = .70
    with pytest.raises(ConfigurationError, match="unknown fields"):
        validate_config(config)


def audited_fixture(config):
    # Synthetic names verify contracts; never research/question definitions.
    config["dataset"]["audited_target_column"] = "label"
    config["target"]["source_value_mapping"] = {0: 0, 1: 1}
    names = [f"fixture_{i}" for i in range(12)]
    config["feature_subsets"].update(
        full=names, f5=names[:5], f10=names[:10], follow_up=names[5:10],
        excluded_direct_status_columns=["other_status"],
    )
    return config


def test_nested_sets_and_forbidden_columns(config):
    config = audited_fixture(config)
    validate_config(config)
    bad = copy.deepcopy(config)
    bad["feature_subsets"]["f5"].reverse()
    with pytest.raises(ConfigurationError, match="ordered F5"):
        validate_config(bad)
    for forbidden in ("label", "other_status", "respondent"):
        bad = copy.deepcopy(config)
        bad["dataset"]["respondent_id_column"] = "respondent"
        bad["feature_subsets"]["full"].append(forbidden)
        with pytest.raises(ConfigurationError, match="cannot be features"):
            validate_config(bad)


def test_duplicate_yaml_key_rejected(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text("seed: 42\nseed: 17\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Duplicate YAML key"):
        load_config(path)


def test_config_hash_and_immutable_view(config, tmp_path):
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    content = yaml.safe_dump(config)
    first.write_text(content, encoding="utf-8")
    second.write_text("# comment\n" + content, encoding="utf-8")
    a, b = load_config(first), load_config(second)
    assert a.sha256 == b.sha256
    assert a.source_sha256 != b.source_sha256
    view = a.as_dict()
    view["seed"] = 0
    assert a.as_dict()["seed"] == 42
