"""Shared questionnaire encoding and frozen adaptive prediction."""

import json

import pandas as pd

from .freeze import frozen_path, load_frozen
from .provenance import ArtifactError, verified_json
from .routing import apply_route, needs_follow_up
from .schema import encode_answer
from .scoring import prompt_cost
from .training import load_model, probabilities


class AdaptivePredictor:
    def __init__(self, config):
        self.manifest, _, self.schema = load_frozen(config, frozen_path(config.as_dict()))
        choices = self.manifest["family_choices"]
        self.sets = self.manifest["schema"]
        self.policy = self.manifest["adaptive_policy"]
        self.initial = load_model(self.manifest["models"][choices["adaptive_initial"]], self.sets["f5"])
        self.follow_up = load_model(self.manifest["models"][choices["adaptive_follow_up"]], self.sets["f10"])

    def initial_questions(self):
        return self.sets["f5"].copy()

    def predict(self, answers, *, request_follow_up=False):
        return predict_adaptive(answers, self.schema, self.sets, self.policy, self.initial, self.follow_up,
                                request_follow_up=request_follow_up)


def encode_required(answers, schema, names):
    values, problems = {}, {}
    for name in names:
        encoded = encode_answer(name, answers.get(name), schema)
        if encoded.status == "complete":
            values[name] = encoded.value
        else:
            problems[name] = encoded.reason
    return values, problems


def predict_adaptive(answers, schema, sets, policy, initial, follow_up, *, request_follow_up=False):
    if not isinstance(answers, dict):
        raise ArtifactError("Answers must be a JSON object keyed by question feature name")
    if set(answers) - set(sets["f10"]):
        raise ArtifactError("Answers contain unrecognized questionnaire feature keys")
    values, problems = encode_required(answers, schema, sets["f5"])
    if problems:
        return {"status": "incomplete", "required_answers": problems}
    p5 = float(probabilities(initial, pd.DataFrame([values]), sets["f5"])[0])
    if needs_follow_up(p5, policy):
        extra, problems = encode_required(answers, schema, sets["follow_up"])
        if problems:
            if request_follow_up and all(name not in answers for name in sets["follow_up"]):
                return {"status": "needs_follow_up", "questions": sets["follow_up"].copy()}
            return {"status": "incomplete", "required_answers": problems}
        p10 = float(probabilities(follow_up, pd.DataFrame([{**values, **extra}]), sets["f10"])[0])
    else:
        p10 = p5  # Not used by the five-question branch.
    score, decision, routed = apply_route(p5, p10, policy)
    used = sets["f10"] if routed else sets["f5"]
    return {"status": "complete", "reported_status_score": float(score),
            "predicted_reported_status": int(decision), "feature_questions": len(used),
            "actual_prompts": prompt_cost(schema, used)}


def predict(config, answers_file):
    answers = verified_json(answers_file)
    result = AdaptivePredictor(config).predict(answers)
    print(json.dumps(result, indent=2))
    return result
