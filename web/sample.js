// The answer the page shows before anyone asks: the engine's real output for this question.
// tests/test_site_bundle.py compares it with what the engine says now. To refresh it, paste the
// JSON from askphysics.web.ask(<the question>).
export const SAMPLE = {
  "answer": {
    "question": "A ball is dropped from 45 m. How fast does it hit the ground?",
    "status": "answered",
    "category": "standard",
    "final_value": 29.7086,
    "unit": "meter / second",
    "value_range": null,
    "equations_used": [
      {
        "id": "kin_v_squared",
        "name": "Velocity-displacement relation (constant acceleration)"
      }
    ],
    "inputs": [
      {
        "symbol": "v0",
        "value": 0.0,
        "unit": "m/s",
        "origin": "assumption"
      },
      {
        "symbol": "a",
        "value": 9.80665,
        "unit": "m/s^2",
        "origin": "constant"
      },
      {
        "symbol": "d",
        "value": 45.0,
        "unit": "m",
        "origin": "given"
      }
    ],
    "steps": [],
    "assumptions": [
      "Released from rest (\"dropped\")",
      "Air resistance is negligible",
      "Gravitational acceleration is constant at standard g"
    ],
    "confidence": {
      "label": "high",
      "score": 0.85
    },
    "caveats": [
      "Discarded root -29.7086 m/s",
      "Limit-case checks are not implemented yet (v0.8)."
    ],
    "explanation": "Using [kin_v_squared], the computed result is 29.7086 meter / second. This assumes: Released from rest (\"dropped\"); Air resistance is negligible; Gravitational acceleration is constant at standard g. (Explanation written by FakeLLMClient.)",
    "redirect": null,
    "models": {
      "classify": "fake",
      "plan": "fake",
      "explain": "fake"
    },
    "plan_attempts": 1
  },
  "display": {
    "result": {
      "value": "29.7086",
      "unit": "m/s"
    },
    "why": null,
    "equations": [
      {
        "id": "kin_v_squared",
        "name": "Velocity-displacement relation (constant acceleration)",
        "math": "v² = v₀² + 2·a·d",
        "source": "OpenStax University Physics Volume 1, Chapter 3 (reference; entry written by the project)"
      }
    ],
    "inputs": [
      {
        "symbol": "v₀",
        "value": "0",
        "unit": "m/s",
        "origin": "assumption"
      },
      {
        "symbol": "a",
        "value": "9.80665",
        "unit": "m/s²",
        "origin": "constant"
      },
      {
        "symbol": "d",
        "value": "45",
        "unit": "m",
        "origin": "given"
      }
    ]
  }
};
