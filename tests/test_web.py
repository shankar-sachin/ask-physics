import json

from askphysics.models import Answer, Confidence, KnownValue
from askphysics.web import answer_payload, ask, info


def test_answered_question_is_display_ready() -> None:
    payload = json.loads(
        ask("How fast does a falling object hit the ground if it is dropped from 20 m?")
    )
    answer, display = payload["answer"], payload["display"]
    assert answer["status"] == "answered"
    assert display["result"] == {"value": "19.8057", "unit": "m/s"}
    assert display["equations"][0]["id"] == "kin_v_squared"
    assert display["equations"][0]["math"] == "v² = v₀² + 2·a·d"
    assert display["equations"][0]["source"]
    assert {"symbol": "v₀", "value": "0", "unit": "m/s", "origin": "assumption"} in display[
        "inputs"
    ]


def test_non_finite_values_are_displayed_in_a_valid_json_payload() -> None:
    answer = Answer(
        question="How fast?",
        status="answered",
        category="standard",
        final_value=float("inf"),
        unit="m/s",
        inputs=[KnownValue(symbol="v0", value=float("nan"), unit="m/s", origin="given")],
        confidence=Confidence(label="low", score=0),
        explanation="",
    )
    payload = answer_payload(answer, {})
    json.dumps(payload, allow_nan=False)
    assert payload["answer"]["final_value"] is None
    assert payload["answer"]["inputs"][0]["value"] is None
    assert payload["display"]["result"] == {"value": "inf", "unit": "m/s"}
    assert payload["display"]["inputs"][0]["value"] == "nan"


def test_refusal_splits_reason_from_redirect() -> None:
    payload = json.loads(ask("How much does the color blue weigh?"))
    answer, display = payload["answer"], payload["display"]
    assert answer["status"] == "refused"
    assert answer["redirect"]
    assert display["why"] and answer["redirect"] not in display["why"]
    assert display["result"] is None


def test_partial_answer_reports_the_failed_stage() -> None:
    payload = json.loads(ask("How many rubber ducks would it take to stop a freight train?"))
    assert payload["answer"]["status"] == "degraded"
    assert any("plan stage failed" in c for c in payload["answer"]["caveats"])


def test_info_reports_version_and_data() -> None:
    data = json.loads(info())
    assert data["version"]
    assert data["data"]["equations"] > 0
