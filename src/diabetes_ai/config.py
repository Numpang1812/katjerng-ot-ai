"""Strict configuration validation without opening survey data or model files."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from .schema import SCHEMA_VERSION


class ConfigurationError(ValueError):
    """Invalid, ambiguous, or unsupported experiment configuration."""


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if not isinstance(key, (str, int)) or isinstance(key, bool):
            raise ConfigurationError("YAML keys must be strings or integers")
        if key in result:
            raise ConfigurationError(f"Duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=True)
    return result


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def _fail(path, message):
    raise ConfigurationError(f"{path}: {message}")


def _exact(expected):
    def check(value, path):
        if type(value) is not type(expected) or value != expected:
            _fail(path, f"must equal {expected!r}")
    return check


def _integer(low, high):
    def check(value, path):
        if type(value) is not int or not low <= value <= high:
            _fail(path, f"must be an integer in [{low}, {high}]")
    return check


def _number(low, high):
    def check(value, path):
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            _fail(path, f"must be a finite number in [{low}, {high}]")
    return check


def _text(value, path):
    if not isinstance(value, str) or not value.strip():
        _fail(path, "must be a nonempty string")


def _nullable(check):
    def optional(value, path):
        if value is not None:
            check(value, path)
    return optional


def _enum(*choices):
    def check(value, path):
        if not isinstance(value, str) or value not in choices:
            _fail(path, f"must be one of {choices}")
    return check


def _list_of(check):
    def validate(value, path):
        if not isinstance(value, list) or not value:
            _fail(path, "must be a nonempty list")
        for index, item in enumerate(value):
            check(item, f"{path}[{index}]")
    return validate


def _names(value, path):
    _list_of(_text)(value, path)
    if len(set(value)) != len(value):
        _fail(path, "must not contain duplicate feature names")


def _mapping(value, path):
    if not isinstance(value, dict) or not value:
        _fail(path, "must be a nonempty mapping of audited source values to 0/1")
    for key, label in value.items():
        if type(key) not in (str, int) or type(label) is not int or label not in (0, 1):
            _fail(path, "must map string/integer source values to integer 0/1")
    if set(value.values()) != {0, 1}:
        _fail(path, "must include both binary classes")


def _boolean(value, path):
    if type(value) is not bool:
        _fail(path, "must be boolean")


_PROBABILITY = _number(0, 1)
_RULES = {
    "config_version": _exact("1.0.0"),
    "experiment_id": _text,
    "seed": _exact(42),
    "dataset": {
        "repository": _exact("UCI"), "id": _exact(891),
        "name": _exact("CDC Diabetes Health Indicators"),
        "source_url": _exact("https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators"),
        "audited_target_column": _nullable(_text),
        "respondent_id_column": _nullable(_text),
        "repeated_respondents_confirmed": _nullable(_boolean),
    },
    "target": {
        "task": _exact("binary_current_reported_status"),
        "negative_label": _exact(0), "positive_label": _exact(1),
        "negative_meaning": _exact("no_reported_diabetes"),
        "positive_meaning": _exact("reported_prediabetes_or_diabetes"),
        "source_value_mapping": _nullable(_mapping),
    },
    "split": {
        "train": _PROBABILITY, "validation": _PROBABILITY, "test": _PROBABILITY,
        "stratified": _exact(True), "group_if_repeated_respondents": _exact(True),
    },
    "schema": {
        "version": _exact(SCHEMA_VERSION),
        "resource": _exact("config/questions.yaml"),
        "missing_or_unknown": _exact("incomplete"),
    },
    "feature_subsets": {
        "full": _nullable(_names), "f5": _nullable(_names),
        "f10": _nullable(_names), "follow_up": _nullable(_names),
        "excluded_direct_status_columns": _nullable(_list_of(_text)),
        "selection_method": _enum("training_only_pending_audit", "training_only_pending_selection"),
    },
    "training": {
        "families": _exact(["logistic_regression", "random_forest"]),
        "sets": _exact(["full", "f5", "f10"]),
        "cv_folds": _integer(2, 10), "cv_stratified": _exact(True),
        "group_cv_if_repeated": _exact(True),
        "search_scoring": _exact("average_precision"),
        "search_budget": {"logistic_regression": _integer(1, 64), "random_forest": _integer(1, 64)},
        "parameter_grid": {
            "logistic_regression": {
                "C": _list_of(_number(0.000001, 1000000)),
                "class_weight": _list_of(_nullable(_exact("balanced"))),
            },
            "random_forest": {
                "n_estimators": _list_of(_integer(1, 2000)),
                "max_depth": _list_of(_nullable(_integer(1, 100))),
                "min_samples_leaf": _list_of(_integer(1, 100)),
                "class_weight": _list_of(_nullable(_exact("balanced"))),
            },
        },
        "n_jobs": _integer(1, 8),
        "calibration": {
            "method": _enum("sigmoid", "isotonic"),
            "cv_folds": _integer(2, 10), "fit_partition": _exact("train_only"),
        },
    },
    "selection": {
        "full_reference": _exact("validation_average_precision"),
        "fixed_family": _exact("validation_average_precision"),
        "family_tie_break": _exact(["logistic_regression", "random_forest"]),
        "fixed_threshold": {
            "objective": _exact("maximum_precision_subject_to_recall"),
            "recall_floor": _PROBABILITY, "candidate_count": _integer(2, 1001),
            "tie_break": _exact("highest_threshold"),
            "infeasible_fallback": _exact("maximum_recall_then_precision_then_highest_threshold"),
        },
    },
    "policy": {
        "feature_question_counts": _exact([5, 10]),
        "uncertainty_rule": _exact("L_le_p5_le_U"),
        "thresholds": _exact("reuse_selected_fixed_five_and_ten"),
        "routing_grid_points": _integer(2, 51),
        "max_routing_candidates": _integer(1, 1326),
        "selection_partition": _exact("validation_only"),
        "objective": _exact("maximum_average_precision_then_minimum_mean_questions"),
        "final_tie_break": _exact("lexicographic_L_U"),
        "infeasible_action": _exact("record_failure_and_do_not_freeze"),
    },
    "proposal_targets": {
        "minimum_recall": _PROBABILITY,
        "maximum_adaptive_mean_feature_questions": _number(5, 10),
        "maximum_adaptive_ap_loss_vs_full": _PROBABILITY,
    },
    "engineering_recommendation": {
        "adaptive_recall_margin_vs_fixed_ten": _PROBABILITY,
        "origin": _exact("recommendation_added_to_proposal"),
    },
    "evaluation": {
        "pr_auc_summary": _exact("average_precision_score"),
        "reliability_bins": _integer(2, 100),
        "require_frozen_manifest": _exact(True),
        "test_access_stage": _exact("evaluate_only_after_freeze"),
    },
    "paths": {key: _text for key in ("raw", "processed", "models", "reports")},
}


def _walk(value, rules, path):
    if not isinstance(value, dict):
        _fail(path, "must be a mapping")
    missing, unknown = rules.keys() - value.keys(), value.keys() - rules.keys()
    if missing or unknown:
        _fail(path, f"missing fields={sorted(missing, key=str)}; unknown fields={sorted(unknown, key=str)}")
    for key, rule in rules.items():
        if isinstance(rule, dict):
            _walk(value[key], rule, f"{path}.{key}")
        else:
            rule(value[key], f"{path}.{key}")


def validate_config(value: dict) -> None:
    """Validate structure and cross-field invariants, permitting unaudited nulls."""
    _walk(value, _RULES, "config")
    split = value["split"]
    for name, intended in (("train", .70), ("validation", .15), ("test", .15)):
        if not math.isclose(split[name], intended, abs_tol=1e-12, rel_tol=0):
            _fail(f"config.split.{name}", f"intended proportion must be {intended}")
    if not math.isclose(sum(split[k] for k in ("train", "validation", "test")), 1, abs_tol=1e-12):
        _fail("config.split", "proportions must sum to one")
    ds, target = value["dataset"], value["target"]
    if ds["repeated_respondents_confirmed"] is True and not ds["respondent_id_column"]:
        _fail("config.dataset", "confirmed repeated respondents require a respondent ID column")
    if (ds["audited_target_column"] is None) != (target["source_value_mapping"] is None):
        _fail("config.target", "audited target column and mapping must be supplied together")
    sets = value["feature_subsets"]
    full = sets["full"]
    selected = [sets[k] for k in ("f5", "f10", "follow_up")]
    if any(s is not None for s in selected):
        if full is None or any(s is None for s in selected):
            _fail("config.feature_subsets", "F5/F10/follow-up must be selected together with audited full set")
        five, ten, follow = selected
        if len(five) != 5 or len(ten) != 10 or five != ten[:5] or follow != ten[5:]:
            _fail("config.feature_subsets", "require ordered F5=F10[:5] and follow_up=F10[5:], lengths 5/10")
        if not set(ten) <= set(full):
            _fail("config.feature_subsets", "F10 must be contained in full")
    if full is not None:
        excluded = set(sets["excluded_direct_status_columns"] or [])
        excluded.update(c for c in (ds["audited_target_column"], ds["respondent_id_column"]) if c)
        if excluded.intersection(full):
            _fail("config.feature_subsets", "target, respondent IDs, and direct status columns cannot be features")
        if ds["audited_target_column"] is None or sets["excluded_direct_status_columns"] is None:
            _fail("config.feature_subsets", "populated subsets require audited target and exclusions")
    for family, grid in value["training"]["parameter_grid"].items():
        combinations = math.prod(len(options) for options in grid.values())
        if value["training"]["search_budget"][family] > combinations:
            _fail("config.training.search_budget", f"{family} budget exceeds grid size {combinations}")
    threshold = value["selection"]["fixed_threshold"]
    if threshold["recall_floor"] != value["proposal_targets"]["minimum_recall"]:
        _fail("config.selection.fixed_threshold", "recall_floor must equal proposal minimum_recall")
    points = value["policy"]["routing_grid_points"]
    if value["policy"]["max_routing_candidates"] < points * (points + 1) // 2:
        _fail("config.policy", "budget must cover every L<=U pair in configured routing grid")


@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable canonical config and separate original-file provenance hash."""

    canonical_json: str
    source_sha256: str
    path: Path

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json.encode("utf-8")).hexdigest()

    def as_dict(self) -> dict:
        return json.loads(self.canonical_json)


def load_config(path: Path | str) -> ExperimentConfig:
    try:
        raw = Path(path).read_bytes()
        value = yaml.load(raw.decode("utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ConfigurationError(f"Cannot load configuration {path}: {error}") from error
    validate_config(value)
    # Source mapping keys may be integers or strings; keep YAML key types by
    # requiring canonical string representation without collapsing collisions.
    mapping = value["target"]["source_value_mapping"]
    if mapping is not None:
        converted = {str(k): v for k, v in mapping.items()}
        if len(converted) != len(mapping):
            _fail("config.target.source_value_mapping", "source values collide when serialized")
        value["target"]["source_value_mapping"] = converted
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return ExperimentConfig(canonical, hashlib.sha256(raw).hexdigest(), Path(path).resolve())
