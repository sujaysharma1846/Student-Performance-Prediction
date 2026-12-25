"""Inference, input validation, and study suggestion utilities.

Loads the trained model pipeline saved at ``models/best_model.joblib`` (which
bundles the train-fitted preprocessing pipeline and selected classifier), validates
all 30 required student input features against the UCI dataset schema, produces
Pass/Fail predictions with probabilities, and generates personalized study tips.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "best_model_metadata.json"

LEAKAGE_COLUMNS: tuple[str, ...] = ("G1", "G2", "G3")

# Exact 30 raw features in the order expected by the trained pipeline.
EXPECTED_FEATURES: tuple[str, ...] = (
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "traveltime",
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
)

# Valid integer ranges grounded in the UCI Student Performance specification.
NUMERIC_RANGES: dict[str, tuple[int, int]] = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 3),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 93),  # Official UCI upper bound is 93 (observed max in mat is 75).
}

# Exact allowed category values from data/raw/student-mat.csv.
CATEGORICAL_OPTIONS: dict[str, tuple[str, ...]] = {
    "school": ("GP", "MS"),
    "sex": ("F", "M"),
    "address": ("R", "U"),
    "famsize": ("GT3", "LE3"),
    "Pstatus": ("A", "T"),
    "Mjob": ("at_home", "health", "other", "services", "teacher"),
    "Fjob": ("at_home", "health", "other", "services", "teacher"),
    "reason": ("course", "home", "other", "reputation"),
    "guardian": ("father", "mother", "other"),
    "schoolsup": ("no", "yes"),
    "famsup": ("no", "yes"),
    "paid": ("no", "yes"),
    "activities": ("no", "yes"),
    "nursery": ("no", "yes"),
    "higher": ("no", "yes"),
    "internet": ("no", "yes"),
    "romantic": ("no", "yes"),
}

# Dataset medians/modes for neutral starting values in the UI.
DEFAULT_STUDENT_INPUT: dict[str, Any] = {
    "school": "GP",
    "sex": "F",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 3,
    "Fedu": 2,
    "Mjob": "other",
    "Fjob": "other",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 1,
    "studytime": 2,
    "failures": 0,
    "schoolsup": "no",
    "famsup": "yes",
    "paid": "no",
    "activities": "yes",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 3,
    "Dalc": 1,
    "Walc": 2,
    "health": 4,
    "absences": 4,
}

# Example profiles for quick interactive exploration.
SAMPLE_PASS_PROFILE: dict[str, Any] = {
    **DEFAULT_STUDENT_INPUT,
    "age": 16,
    "Medu": 4,
    "Fedu": 4,
    "Mjob": "health",
    "Fjob": "services",
    "studytime": 3,
    "failures": 0,
    "paid": "no",
    "higher": "yes",
    "internet": "yes",
    "goout": 2,
    "Dalc": 1,
    "Walc": 1,
    "absences": 0,
}

SAMPLE_AT_RISK_PROFILE: dict[str, Any] = {
    **DEFAULT_STUDENT_INPUT,
    "age": 18,
    "Medu": 1,
    "Fedu": 1,
    "Mjob": "at_home",
    "Fjob": "other",
    "traveltime": 3,
    "studytime": 1,
    "failures": 2,
    "schoolsup": "yes",
    "famsup": "no",
    "paid": "no",
    "higher": "no",
    "internet": "no",
    "romantic": "yes",
    "goout": 5,
    "Dalc": 3,
    "Walc": 4,
    "absences": 18,
}

# Human-readable labels for Streamlit selectboxes.
VALUE_LABELS: dict[str, dict[Any, str]] = {
    "school": {"GP": "GP — Gabriel Pereira", "MS": "MS — Mousinho da Silveira"},
    "sex": {"F": "Female (F)", "M": "Male (M)"},
    "address": {"U": "Urban (U)", "R": "Rural (R)"},
    "famsize": {"GT3": "Greater than 3 (GT3)", "LE3": "3 or fewer (LE3)"},
    "Pstatus": {"T": "Living together (T)", "A": "Living apart (A)"},
    "Mjob": {
        "at_home": "At home",
        "health": "Health care",
        "other": "Other",
        "services": "Civil services",
        "teacher": "Teacher",
    },
    "Fjob": {
        "at_home": "At home",
        "health": "Health care",
        "other": "Other",
        "services": "Civil services",
        "teacher": "Teacher",
    },
    "reason": {
        "course": "Course preference",
        "home": "Close to home",
        "reputation": "School reputation",
        "other": "Other",
    },
    "guardian": {"mother": "Mother", "father": "Father", "other": "Other"},
    "yesno": {"no": "No", "yes": "Yes"},
    "education": {
        0: "0 — None",
        1: "1 — Primary (4th grade)",
        2: "2 — 5th to 9th grade",
        3: "3 — Secondary education",
        4: "4 — Higher education",
    },
    "traveltime": {
        1: "1 — < 15 min",
        2: "2 — 15 to 30 min",
        3: "3 — 30 min to 1 hour",
        4: "4 — > 1 hour",
    },
    "studytime": {
        1: "1 — < 2 hours / week",
        2: "2 — 2 to 5 hours / week",
        3: "3 — 5 to 10 hours / week",
        4: "4 — > 10 hours / week",
    },
    "failures": {
        0: "0 — None",
        1: "1 — 1 past failure",
        2: "2 — 2 past failures",
        3: "3 — 3+ past failures",
    },
    "scale_low_high": {
        1: "1 — Very low",
        2: "2 — Low",
        3: "3 — Moderate",
        4: "4 — High",
        5: "5 — Very high",
    },
    "scale_quality": {
        1: "1 — Very bad",
        2: "2 — Bad",
        3: "3 — Average",
        4: "4 — Good",
        5: "5 — Excellent",
    },
}


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the saved sklearn inference pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{model_path}'. "
            "Run 'python -m src.train' first to generate models/best_model.joblib."
        )
    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model from '{model_path}': {exc}") from exc

    if not (hasattr(model, "predict") and hasattr(model, "predict_proba")):
        raise RuntimeError(
            "Loaded model does not support both predict() and predict_proba()."
        )
    return model


def load_model_metadata(metadata_path: Path = DEFAULT_METADATA_PATH) -> dict[str, Any]:
    """Load best_model_metadata.json if present; return empty dict if missing."""
    if not metadata_path.exists():
        return {}
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def validate_student_input(
    student_data: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Validate all 30 required student features.

    Returns:
        (cleaned_data, errors) where ``errors`` is empty when input is valid.
    """
    errors: list[str] = []
    cleaned: dict[str, Any] = {}

    if not isinstance(student_data, dict):
        return {}, ["Input data must be provided as a dictionary."]

    # Guard against accidental grade leakage fields
    leaked = [col for col in LEAKAGE_COLUMNS if col in student_data]
    if leaked:
        errors.append(
            f"Grade columns {leaked} must not be provided as inputs (excluded to prevent data leakage)."
        )

    missing = [feat for feat in EXPECTED_FEATURES if feat not in student_data]
    if missing:
        errors.append(f"Missing required features ({len(missing)}): {', '.join(missing)}")

    for feat in EXPECTED_FEATURES:
        if feat not in student_data:
            continue
        raw_val = student_data[feat]

        if feat in NUMERIC_RANGES:
            lo, hi = NUMERIC_RANGES[feat]
            if isinstance(raw_val, bool) or raw_val is None:
                errors.append(f"'{feat}' must be an integer between {lo} and {hi}.")
                continue
            try:
                num_val = float(raw_val)
            except (TypeError, ValueError):
                errors.append(f"'{feat}' must be a valid integer between {lo} and {hi}.")
                continue
            if math.isnan(num_val) or math.isinf(num_val) or not num_val.is_integer():
                errors.append(f"'{feat}' must be a whole number between {lo} and {hi}.")
                continue
            int_val = int(num_val)
            if not (lo <= int_val <= hi):
                errors.append(f"'{feat}' value {int_val} is out of valid range [{lo}, {hi}].")
                continue
            cleaned[feat] = int_val

        elif feat in CATEGORICAL_OPTIONS:
            allowed = CATEGORICAL_OPTIONS[feat]
            if not isinstance(raw_val, str) or raw_val not in allowed:
                errors.append(
                    f"'{feat}' value {raw_val!r} is invalid. Allowed values: {', '.join(allowed)}."
                )
                continue
            cleaned[feat] = raw_val

    return cleaned, errors


def build_input_dataframe(cleaned_data: dict[str, Any]) -> pd.DataFrame:
    """Create a single-row DataFrame ordered to match the trained model schema."""
    return pd.DataFrame([{feat: cleaned_data[feat] for feat in EXPECTED_FEATURES}])


def classify_risk_tier(fail_probability: float) -> str:
    """Map predicted probability of failing to an interpretable risk tier."""
    if fail_probability >= 0.55:
        return "High"
    if fail_probability >= 0.35:
        return "Moderate"
    return "Low"


def predict_student_performance(
    student_data: dict[str, Any],
    model: Any,
) -> dict[str, Any]:
    """Validate input and return Pass/Fail prediction with probabilities."""
    cleaned, errors = validate_student_input(student_data)
    if errors:
        raise ValueError("Invalid student input:\n- " + "\n- ".join(errors))

    input_df = build_input_dataframe(cleaned)
    pred_class = int(model.predict(input_df)[0])
    proba = model.predict_proba(input_df)[0]

    classes = list(getattr(model, "classes_", [0, 1]))
    fail_idx = classes.index(0)
    pass_idx = classes.index(1)

    fail_prob = float(proba[fail_idx])
    pass_prob = float(proba[pass_idx])
    label = "PASS" if pred_class == 1 else "FAIL"
    confidence = pass_prob if pred_class == 1 else fail_prob

    return {
        "label": label,
        "predicted_class": pred_class,
        "pass_probability": pass_prob,
        "fail_probability": fail_prob,
        "confidence": confidence,
        "risk_tier": classify_risk_tier(fail_prob),
        "cleaned_input": cleaned,
    }


def extract_profile_factors(student_data: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Summarize observable risk indicators and protective strengths from inputs."""
    risks: list[str] = []
    strengths: list[str] = []

    failures = student_data["failures"]
    if failures >= 2:
        risks.append(f"Multiple past class failures ({failures})")
    elif failures == 1:
        risks.append("One past class failure")
    else:
        strengths.append("No past class failures")

    studytime = student_data["studytime"]
    if studytime == 1:
        risks.append("Low weekly study time (< 2 hours/week)")
    elif studytime >= 3:
        strengths.append("Strong weekly study commitment (5+ hours/week)")

    absences = student_data["absences"]
    if absences >= 10:
        risks.append(f"High number of absences ({absences})")
    elif absences <= 4:
        strengths.append(f"Low absences ({absences})")

    if student_data["higher"] == "no":
        risks.append("Not currently planning to pursue higher education")
    else:
        strengths.append("Motivated to pursue higher education")

    if student_data["goout"] >= 4:
        risks.append(f"Frequent going out with friends ({student_data['goout']}/5)")

    if student_data["Dalc"] >= 3 or student_data["Walc"] >= 4:
        risks.append(
            f"Elevated alcohol consumption (weekday {student_data['Dalc']}/5, weekend {student_data['Walc']}/5)"
        )

    if student_data["internet"] == "no":
        risks.append("No home internet access for online study resources")
    else:
        strengths.append("Home internet access available")

    if student_data["famrel"] >= 4:
        strengths.append(f"Strong family relationships ({student_data['famrel']}/5)")
    elif student_data["famrel"] <= 2:
        risks.append(f"Strained family support environment ({student_data['famrel']}/5)")

    if student_data["traveltime"] >= 3:
        risks.append("Long daily commute to school (30+ min)")

    if student_data["schoolsup"] == "yes":
        strengths.append("Already enrolled in extra school educational support")

    if student_data["paid"] == "yes":
        strengths.append("Receiving extra paid Mathematics tutoring")

    if student_data["health"] <= 2:
        risks.append(f"Lower reported health status ({student_data['health']}/5)")

    return risks, strengths


def generate_study_suggestions(
    student_data: dict[str, Any],
    prediction_label: str,
    fail_probability: float,
) -> list[dict[str, str]]:
    """Return prioritized, actionable study improvement suggestions.

    Suggestions are heuristic educational recommendations tied to the student's
    input profile — not causal guarantees.
    """
    suggestions: list[dict[str, str]] = []

    if student_data["failures"] >= 1:
        suggestions.append(
            {
                "priority": "High",
                "area": "Foundational Math Recovery",
                "tip": (
                    "Review core topics from earlier terms before exam periods. "
                    "Short, structured diagnostic quizzes and targeted practice sets "
                    "help close gaps left by past class failures."
                ),
            }
        )

    if student_data["absences"] >= 10:
        suggestions.append(
            {
                "priority": "High",
                "area": "Attendance Consistency",
                "tip": (
                    f"With {student_data['absences']} recorded absences, recovering missed "
                    "lessons is critical. Request class notes/worksheets promptly and set "
                    "a goal to cut missed classes substantially over the next term."
                ),
            }
        )
    elif student_data["absences"] >= 6:
        suggestions.append(
            {
                "priority": "Medium",
                "area": "Attendance Tracking",
                "tip": (
                    "Try to keep absences low and catch up within 48 hours whenever a "
                    "Mathematics class is missed so cumulative concepts stay clear."
                ),
            }
        )

    if student_data["studytime"] == 1:
        suggestions.append(
            {
                "priority": "High",
                "area": "Weekly Study Schedule",
                "tip": (
                    "Current study time is under 2 hours/week. Start by building a consistent "
                    "routine of 30–45 minutes per day (3.5–5 hours/week) using active problem solving."
                ),
            }
        )
    elif student_data["studytime"] == 2:
        suggestions.append(
            {
                "priority": "Medium",
                "area": "Deepen Study Efficiency",
                "tip": (
                    "Shift part of your 2–5 weekly study hours to timed practice problems, "
                    "error logs, and spaced repetition rather than passive rereading."
                ),
            }
        )

    if student_data["higher"] == "no":
        suggestions.append(
            {
                "priority": "Medium",
                "area": "Goal Setting & Motivation",
                "tip": (
                    "Connect Mathematics performance to concrete personal goals (vocational "
                    "programs, certifications, or career paths) and break the term into small, "
                    "achievable milestone targets."
                ),
            }
        )

    if student_data["goout"] >= 4:
        suggestions.append(
            {
                "priority": "Medium",
                "area": "Time Balance",
                "tip": (
                    "Balance frequent social outings with protected study blocks—scheduling "
                    "homework before evening plans helps keep weekdays consistent."
                ),
            }
        )

    if student_data["Dalc"] >= 3 or student_data["Walc"] >= 4:
        suggestions.append(
            {
                "priority": "Medium",
                "area": "Focus & Recovery Habits",
                "tip": (
                    "Reducing weekday/weekend alcohol consumption and prioritizing regular sleep "
                    "can meaningfully improve memory consolidation, attention, and morning class focus."
                ),
            }
        )

    if student_data["internet"] == "no":
        suggestions.append(
            {
                "priority": "Medium",
                "area": "Offline Study Resources",
                "tip": (
                    "Without home internet access, make use of school library hours, printed "
                    "problem booklets, or downloaded offline study videos and worked examples."
                ),
            }
        )

    if student_data["schoolsup"] == "no" and (
        prediction_label == "FAIL" or fail_probability >= 0.40
    ):
        suggestions.append(
            {
                "priority": "High" if prediction_label == "FAIL" else "Medium",
                "area": "Academic Support",
                "tip": (
                    "Consider requesting extra school-provided tutoring, office hours, or "
                    "peer study groups early—before the next graded assessment."
                ),
            }
        )

    if student_data["famsup"] == "no" and student_data["famrel"] <= 2:
        suggestions.append(
            {
                "priority": "Low",
                "area": "Quiet Study Environment",
                "tip": (
                    "Seek out a quiet, supportive study space such as the school library or "
                    "an after-school homework club if studying at home is difficult."
                ),
            }
        )

    if student_data["traveltime"] >= 3:
        suggestions.append(
            {
                "priority": "Low",
                "area": "Commute-Friendly Revision",
                "tip": (
                    "Use part of a longer commute for low-effort review such as formula "
                    "flashcards or audio recaps of key concepts."
                ),
            }
        )

    if student_data["health"] <= 2:
        suggestions.append(
            {
                "priority": "Medium",
                "area": "Health & Well-Being",
                "tip": (
                    "Sustained academic progress relies on sleep, nutrition, and well-being. "
                    "Check in with a school counselor or trusted adult if health challenges are affecting class."
                ),
            }
        )

    if not suggestions:
        suggestions.append(
            {
                "priority": "Keep Going",
                "area": "Maintain Current Habits",
                "tip": (
                    "Your current profile shows strong academic habits. Keep up steady weekly "
                    "practice, regular attendance, and periodic self-tests ahead of exams."
                ),
            }
        )

    # Sort highest priority items first
    order = {"High": 0, "Medium": 1, "Low": 2, "Keep Going": 3}
    suggestions.sort(key=lambda item: order.get(item["priority"], 4))
    return suggestions
