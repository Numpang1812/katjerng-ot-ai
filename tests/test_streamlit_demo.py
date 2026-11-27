from pathlib import Path

import pytest

from diabetes_ai import inference

ROOT = Path(__file__).resolve().parents[1]


def test_demo_renders_initial_and_waits_for_all_follow_ups(monkeypatch):
    simulator = pytest.importorskip("streamlit.testing.v1")
    names = list("abcdefghij")

    class DemoPredictor:
        schema = {"features": [
            {"feature_name": name, "display_wording": name, "human_answer_mapping": {"yes": 1, "no": 0}}
            for name in names]}

        def __init__(self, config):
            pass

        def initial_questions(self):
            return names[:5]

        def predict(self, answers, *, request_follow_up=False):
            if any(answer != "yes" for answer in answers.values()):
                return {"status": "incomplete"}
            if request_follow_up:
                return {"status": "needs_follow_up", "questions": names[5:]}
            assert set(answers) == set(names)
            return {"status": "complete", "predicted_reported_status": 1, "reported_status_score": 0.7,
                    "feature_questions": 10, "actual_prompts": 10}

    monkeypatch.setattr(inference, "AdaptivePredictor", DemoPredictor)
    monkeypatch.chdir(ROOT)
    app = simulator.AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=30).run()
    assert not app.exception and len(app.selectbox) == 5
    app.button[0].click().run()
    assert app.info and len(app.selectbox) == 5
    for widget in app.selectbox:
        widget.select("yes")
    app.button[0].click().run()
    assert not app.exception and len(app.selectbox) == 10
    for widget in list(app.selectbox)[5:]:
        widget.select("yes")
    app.button[1].click().run()
    assert not app.exception
    assert any("10 feature questions" in caption.value for caption in app.caption)
