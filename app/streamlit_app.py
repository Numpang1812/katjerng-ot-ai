"""Minimal local UI using the same frozen adaptive predictor as the CLI."""

import os

import streamlit as st

from diabetes_ai.config import ConfigurationError, load_config
from diabetes_ai.inference import AdaptivePredictor
from diabetes_ai.provenance import ArtifactError
from diabetes_ai.schema import SchemaNotAuditedError


def show_questions(names, schema):
    answers = {}
    for name in names:
        question = schema[name]
        mapping = question["human_answer_mapping"]
        if mapping.get("mode") == "integer_identity":
            domain = question["allowed_codes"]
            lower, upper = (min(domain), max(domain)) if isinstance(domain, list) else (
                domain["minimum"], domain["maximum"])
            answers[name] = st.number_input(question["display_wording"], min_value=lower,
                                            max_value=upper, value=None, step=1, key=name)
        else:
            answers[name] = st.selectbox(question["display_wording"], list(mapping) + ["Unknown / prefer not to answer"],
                                         index=None, key=name)
    return answers


def show_result(result):
    if result["status"] != "complete":
        st.info("Incomplete: no classification for missing or unsupported answers.")
        return
    labels = {0: "No reported diabetes", 1: "Reported prediabetes or diabetes"}
    st.write(f"Predicted survey class: {labels[result['predicted_reported_status']]}")
    st.write(f"Reported-status score: {result['reported_status_score']:.3f}")
    st.caption(f"{result['feature_questions']} feature questions; {result['actual_prompts']} input prompts")


def main():
    st.title("Diabetes survey-status research demo")
    st.caption("Classifies reported survey status. Does not diagnose diabetes, forecast onset, or give clinical advice. "
               "Use example answers only; this app does not save answers.")
    try:
        config = load_config(os.environ.get("DIABETES_AI_CONFIG", "config/experiment_train.yaml"))
        predictor = AdaptivePredictor(config)
    except (ArtifactError, ConfigurationError, SchemaNotAuditedError, OSError) as error:
        st.error(f"Frozen experiment unavailable: {error}")
        return
    schema = {question["feature_name"]: question for question in predictor.schema["features"]}
    with st.form("initial"):
        initial = show_questions(predictor.initial_questions(), schema)
        if st.form_submit_button("Continue"):
            st.session_state["submitted_initial"] = initial
            st.session_state.pop("submitted_follow_up", None)
    if "submitted_initial" not in st.session_state:
        return
    initial = st.session_state["submitted_initial"]
    result = predictor.predict(initial, request_follow_up=True)
    if result["status"] == "needs_follow_up":
        st.write("Five follow-up questions")
        with st.form("follow_up"):
            extra = show_questions(result["questions"], schema)
            if st.form_submit_button("Show result"):
                st.session_state["submitted_follow_up"] = extra
        if "submitted_follow_up" not in st.session_state:
            return
        result = predictor.predict({**initial, **st.session_state["submitted_follow_up"]})
    show_result(result)


if __name__ == "__main__":
    main()
