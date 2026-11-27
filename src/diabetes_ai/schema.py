"""Shared, versioned question loading and explicit answer-code mappings."""

import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import yaml

SCHEMA_VERSION = "1.0.0"


class SchemaNotAuditedError(ValueError):
    """Verified survey definitions are unavailable or inconsistent."""


def load_schema(path: Path | str = "config/questions.yaml") -> dict:
    from .config import _UniqueKeyLoader
    try:
        schema = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise SchemaNotAuditedError(f"Cannot load question schema {path}: {error}") from error
    validate_question_schema(schema)
    return schema


def validate_question_schema(schema: dict) -> None:
    if not isinstance(schema, dict) or schema.get("schema_version") != SCHEMA_VERSION:
        raise SchemaNotAuditedError("Unsupported question schema version")
    expected = {"schema_version", "dataset_id", "metadata_sha256", "definition_scope", "target",
                "id_columns", "forbidden_feature_columns", "features", "question_sets", "counting"}
    if set(schema) != expected:
        raise SchemaNotAuditedError("Question schema has missing or unknown root fields")
    digest = schema["metadata_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise SchemaNotAuditedError("Question schema requires its actual UCI metadata SHA-256")
    target = schema["target"]
    if not isinstance(target, dict) or target.get("feature_name") != "Diabetes_binary" or target.get("allowed_codes") != [0, 1] or target.get("binary_mapping") != {"0": 0, "1": 1}:
        raise SchemaNotAuditedError("Question schema must preserve the audited binary target mapping")
    if schema.get("dataset_id") != 891 or not isinstance(schema.get("features"), list):
        raise SchemaNotAuditedError("Question schema must describe UCI 891 features")
    names = []
    required = {"feature_name", "source_definition", "citations", "display_wording", "type",
                "allowed_codes", "human_answer_mapping", "units", "missing_answer_policy",
                "prompt_cost", "verification"}
    for feature in schema["features"]:
        if not isinstance(feature, dict) or set(feature) != required:
            raise SchemaNotAuditedError("Question feature has missing or unknown fields")
        name = feature["feature_name"]
        if not isinstance(name, str) or not name:
            raise SchemaNotAuditedError("Feature names must be nonempty strings")
        names.append(name)
        if feature["type"] not in ("binary", "ordinal", "integer"):
            raise SchemaNotAuditedError(f"Unsupported question type: {name}")
        if feature["missing_answer_policy"] != "incomplete":
            raise SchemaNotAuditedError(f"No validated imputation policy exists: {name}")
        if not feature["source_definition"] or not feature["citations"]:
            raise SchemaNotAuditedError(f"Question definition/citation missing: {name}")
        if not isinstance(feature["citations"], list) or any(
            not isinstance(c, dict) or set(c) != {"url", "locator"}
            or not isinstance(c["url"], str) or not c["url"].startswith("https://")
            or not isinstance(c["locator"], str) or not c["locator"]
            for c in feature["citations"]
        ):
            raise SchemaNotAuditedError(f"Invalid source citation: {name}")
        domain = feature["allowed_codes"]
        if isinstance(domain, list):
            if not domain or any(type(v) is not int for v in domain) or len(set(domain)) != len(domain):
                raise SchemaNotAuditedError(f"Invalid code list: {name}")
        elif isinstance(domain, dict):
            if set(domain) != {"minimum", "maximum"} or type(domain["minimum"]) is not int:
                raise SchemaNotAuditedError(f"Invalid integer domain: {name}")
            if domain["maximum"] is not None and (
                type(domain["maximum"]) is not int or domain["maximum"] < domain["minimum"]
            ):
                raise SchemaNotAuditedError(f"Invalid domain bounds: {name}")
        else:
            raise SchemaNotAuditedError(f"Missing domain: {name}")
        verification = feature["verification"]
        if not isinstance(verification, dict) or set(verification) != {"status", "unresolved"} or not isinstance(verification["unresolved"], list):
            raise SchemaNotAuditedError(f"Invalid verification record: {name}")
        cost = feature["prompt_cost"]
        if not isinstance(cost, dict) or not {"feature_questions", "actual_prompts"} <= set(cost) or type(cost["feature_questions"]) is not int or cost["feature_questions"] != 1:
            raise SchemaNotAuditedError(f"Invalid prompt cost: {name}")
        verified = feature["verification"]["status"] == "verified"
        if feature["verification"]["status"] not in ("verified", "unresolved"):
            raise SchemaNotAuditedError(f"Invalid verification status: {name}")
        if verified:
            if not feature["display_wording"] or not feature["human_answer_mapping"]:
                raise SchemaNotAuditedError(f"Verified question needs wording and mapping: {name}")
            if feature["verification"]["unresolved"]:
                raise SchemaNotAuditedError(f"Verified question still has unresolved definitions: {name}")
            cost = feature["prompt_cost"]
            if cost.get("feature_questions") != 1 or type(cost.get("actual_prompts")) is not int or cost["actual_prompts"] < 1:
                raise SchemaNotAuditedError(f"Verified question needs explicit prompt cost: {name}")
            mapping = feature["human_answer_mapping"]
            if not isinstance(mapping, dict):
                raise SchemaNotAuditedError(f"Invalid human mapping: {name}")
            if mapping.get("mode") == "integer_identity" and (feature["type"] != "integer" or set(mapping) != {"mode"}):
                raise SchemaNotAuditedError(f"Invalid integer identity mapping: {name}")
            if mapping.get("mode") != "integer_identity":
                if any(not allowed_code(feature, code) for code in mapping.values()):
                    raise SchemaNotAuditedError(f"Human mapping has an illegal code: {name}")
        elif not feature["verification"]["unresolved"]:
            raise SchemaNotAuditedError(f"Unresolved question needs a reason: {name}")
        elif feature["human_answer_mapping"] is not None or feature["display_wording"] is not None or cost["actual_prompts"] is not None:
            raise SchemaNotAuditedError(f"Unresolved human definitions must remain unset: {name}")
    if len(names) != len(set(names)):
        raise SchemaNotAuditedError("Duplicate question feature names")
    if set(names).intersection(schema.get("forbidden_feature_columns", [])):
        raise SchemaNotAuditedError("IDs or target cannot be questionnaire/model features")
    sets = schema["question_sets"]
    if not isinstance(sets, dict) or set(sets) != {"full", "f5", "f10", "follow_up"}:
        raise SchemaNotAuditedError("Question sets have missing or unknown fields")
    if sets["full"] != names:
        raise SchemaNotAuditedError("Full feature order differs from question definitions")
    small = [sets[k] for k in ("f5", "f10", "follow_up")]
    if any(v is not None for v in small):
        if any(v is None for v in small):
            raise SchemaNotAuditedError("Questionnaire subsets must be selected together")
        five, ten, follow = small
        if len(five) != 5 or len(ten) != 10 or len(set(ten)) != 10 or five != ten[:5] or follow != ten[5:]:
            raise SchemaNotAuditedError("Questionnaire subsets violate ordered five/ten contract")
        if not set(ten) <= set(eligible_question_features(schema)):
            raise SchemaNotAuditedError("Unresolved or unknown questions cannot enter F5/F10")


def require_audited_schema(schema: dict) -> None:
    validate_question_schema(schema)


def eligible_question_features(schema: dict) -> list[str]:
    return [q["feature_name"] for q in schema["features"] if q["verification"]["status"] == "verified"]


def allowed_code(question: dict, value) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value != int(value):
        return False
    domain = question["allowed_codes"]
    if isinstance(domain, list):
        return value in domain
    return value >= domain["minimum"] and (domain["maximum"] is None or value <= domain["maximum"])


@dataclass(frozen=True)
class EncodedAnswer:
    status: str
    value: int | None
    reason: str | None


def encode_answer(feature_name: str, answer, schema: dict) -> EncodedAnswer:
    """Encode one supported answer; never infer missing values or unresolved mappings."""
    question = next((q for q in schema["features"] if q["feature_name"] == feature_name), None)
    if question is None:
        return EncodedAnswer("incomplete", None, "Unknown feature")
    if question["verification"]["status"] != "verified":
        return EncodedAnswer("incomplete", None, "Question definition or human mapping unresolved")
    mapping = question["human_answer_mapping"]
    if isinstance(answer, str):
        normalized = answer.strip().casefold()
        code = {str(k).casefold(): v for k, v in mapping.items()}.get(normalized)
    else:
        code = answer
    if allowed_code(question, code):
        return EncodedAnswer("complete", int(code), None)
    return EncodedAnswer("incomplete", None, "Missing, unknown, or unsupported answer")
