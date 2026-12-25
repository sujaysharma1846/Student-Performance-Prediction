"""Student Performance Prediction System — Streamlit Web Application.

Loads the pre-trained best model pipeline from ``models/best_model.joblib`` (with
its bundled preprocessing pipeline), validates all 30 UCI Student Performance
features, displays Pass/Fail predictions with probabilities, offers tailored
study improvement suggestions, and presents a model/EDA evaluation dashboard.

Run:
    .venv/bin/streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.predict import (
    CATEGORICAL_OPTIONS,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_STUDENT_INPUT,
    EXPECTED_FEATURES,
    NUMERIC_RANGES,
    SAMPLE_AT_RISK_PROFILE,
    SAMPLE_PASS_PROFILE,
    VALUE_LABELS,
    extract_profile_factors,
    generate_study_suggestions,
    load_model,
    load_model_metadata,
    predict_student_performance,
    validate_student_input,
)

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EVAL_CSV_PATH = REPORTS_DIR / "model_evaluation.csv"
EVAL_JSON_PATH = REPORTS_DIR / "model_evaluation.json"
PREP_METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "preprocessing_metadata.json"

# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .hero-card {
        background: linear-gradient(135deg, #16324F 0%, #24527A 100%);
        color: #FFFFFF;
        padding: 1.45rem 1.75rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(22, 50, 79, 0.14);
    }
    .hero-card h1 {
        color: #FFFFFF;
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-card p {
        color: #E2ECF5;
        font-size: 0.98rem;
        margin: 0;
        line-height: 1.45;
    }
    .disclaimer-strip {
        background-color: #FFF8E7;
        border-left: 4px solid #D97706;
        color: #5F3D04;
        padding: 0.72rem 1rem;
        border-radius: 8px;
        font-size: 0.9rem;
        margin-bottom: 1.1rem;
    }
    .result-banner-pass {
        background: linear-gradient(135deg, #E8F6EE 0%, #D4EFE0 100%);
        border: 1.5px solid #2E8B57;
        border-left: 7px solid #1F7A4A;
        color: #134E2E;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin: 0.6rem 0 1rem 0;
    }
    .result-banner-fail {
        background: linear-gradient(135deg, #FDECEC 0%, #FAD7D7 100%);
        border: 1.5px solid #D64545;
        border-left: 7px solid #B02A2A;
        color: #6B1A1A;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin: 0.6rem 0 1rem 0;
    }
    .result-title {
        font-size: 1.65rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: 0.01em;
    }
    .result-subtitle {
        font-size: 0.96rem;
        margin: 0.3rem 0 0 0;
        opacity: 0.92;
    }
    .suggestion-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #3B6FB6;
        border-radius: 10px;
        padding: 0.82rem 1rem;
        margin-bottom: 0.65rem;
    }
    .suggestion-card-high {
        border-left-color: #C0392B;
        background: #FFF9F9;
    }
    .suggestion-card-medium {
        border-left-color: #D97706;
        background: #FFFDF7;
    }
    .suggestion-card-keep {
        border-left-color: #2E8B57;
        background: #F5FBF7;
    }
    .badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        padding: 0.14rem 0.48rem;
        border-radius: 999px;
        margin-right: 0.45rem;
        vertical-align: middle;
    }
    .badge-high { background: #FDE2E2; color: #9B1C1C; }
    .badge-medium { background: #FEF3C7; color: #92400E; }
    .badge-low { background: #E0ECFF; color: #1E40AF; }
    .badge-keep { background: #DCFCE7; color: #166534; }
    .section-caption {
        color: #4B5563;
        font-size: 0.88rem;
        margin-top: -0.35rem;
        margin-bottom: 0.6rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
    }
</style>
"""


# ---------------------------------------------------------------------------
# Cached resource loaders with graceful error handling
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_model() -> Any:
    """Cache the loaded scikit-learn pipeline across Streamlit reruns."""
    return load_model(DEFAULT_MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_cached_json(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def get_cached_csv(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------
def _apply_profile(profile: dict[str, Any]) -> None:
    """Populate Streamlit widget keys with a preset student profile."""
    for feat in EXPECTED_FEATURES:
        st.session_state[f"input_{feat}"] = profile[feat]


def _init_session_state() -> None:
    for feat in EXPECTED_FEATURES:
        key = f"input_{feat}"
        if key not in st.session_state:
            st.session_state[key] = DEFAULT_STUDENT_INPUT[feat]
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None


# ---------------------------------------------------------------------------
# Visualization helper for prediction probabilities
# ---------------------------------------------------------------------------
def create_probability_chart(pass_prob: float, fail_prob: float) -> plt.Figure:
    """Create a clean horizontal probability bar chart."""
    fig, ax = plt.subplots(figsize=(6.4, 2.35))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    labels = ["FAIL (G3 < 10)", "PASS (G3 >= 10)"]
    values = [fail_prob * 100, pass_prob * 100]
    colors = ["#D64545", "#2E8B57"]

    bars = ax.barh(labels, values, color=colors, height=0.52, edgecolor="white")
    ax.axvline(50, color="#64748B", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.text(50, 1.42, "50% threshold", ha="center", va="bottom", fontsize=8, color="#475569")

    for bar, val in zip(bars, values):
        text_x = min(val + 1.8, 92.0)
        ha = "left" if val < 82 else "right"
        color = "#1F2937" if val < 82 else "#FFFFFF"
        if ha == "right":
            text_x = val - 2.2
        ax.text(
            text_x,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha=ha,
            fontsize=10.5,
            fontweight="bold",
            color=color,
        )

    ax.set_xlim(0, 100)
    ax.set_xlabel("Predicted Probability (%)")
    ax.set_title("Class Probability Breakdown", fontsize=11, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def _select_with_labels(
    label: str,
    options: tuple[Any, ...],
    label_map: dict[Any, str],
    key: str,
    help_text: str | None = None,
) -> Any:
    return st.selectbox(
        label,
        options=list(options),
        format_func=lambda val: label_map.get(val, str(val)),
        key=key,
        help=help_text,
    )


# ---------------------------------------------------------------------------
# UI sections
# ---------------------------------------------------------------------------
def render_sidebar(model_meta: dict[str, Any]) -> None:
    with st.sidebar:
        st.markdown("### 🎓 Student Predictor")
        st.caption(
            "Early-term Mathematics outcome estimator built with Scikit-learn & Streamlit."
        )
        st.divider()

        st.markdown("#### Quick Example Profiles")
        st.caption("Load sample inputs into the form below to test quickly:")
        if st.button("Load Dataset Median", width="stretch"):
            _apply_profile(DEFAULT_STUDENT_INPUT)
            st.session_state["last_result"] = None
            st.rerun()
        if st.button("Load Passing Example", width="stretch"):
            _apply_profile(SAMPLE_PASS_PROFILE)
            st.session_state["last_result"] = None
            st.rerun()
        if st.button("Load At-Risk Example", width="stretch"):
            _apply_profile(SAMPLE_AT_RISK_PROFILE)
            st.session_state["last_result"] = None
            st.rerun()

        st.divider()
        st.markdown("#### Active Model")
        model_name = model_meta.get("selected_model", "Logistic Regression")
        test_metrics = model_meta.get("test_metrics", {})
        st.markdown(f"**Model:** `{model_name}`")
        if test_metrics:
            col_a, col_b = st.columns(2)
            col_a.metric("Test F1", f"{test_metrics.get('f1_score', 0):.3f}")
            col_b.metric("Accuracy", f"{test_metrics.get('accuracy', 0)*100:.1f}%")
            col_c, col_d = st.columns(2)
            col_c.metric("Fail Recall", f"{test_metrics.get('fail_recall', 0)*100:.1f}%")
            col_d.metric("ROC-AUC", f"{test_metrics.get('roc_auc', 0):.3f}")
        st.caption(
            "Uses bundled preprocessing pipeline (`models/best_model.joblib`). "
            "No `G1`/`G2`/`G3` grades are used."
        )

        st.divider()
        st.warning(
            "**Educational Estimate Only**\n\n"
            "Predictions are statistical estimates from historical school data, "
            "not guarantees of student success or failure."
        )


def render_input_form() -> tuple[bool, dict[str, Any]]:
    """Render all 30 required UCI student features inside a structured form."""
    st.markdown("### Student Information Form")
    st.markdown(
        '<p class="section-caption">'
        "Complete all 30 student profile attributes below. Prior exam grades "
        "(<code>G1</code>, <code>G2</code>, <code>G3</code>) are intentionally excluded "
        "to support leak-free early estimation."
        "</p>",
        unsafe_allow_html=True,
    )

    with st.form("student_input_form", border=True):
        # Section 1: Demographics & School (9 features)
        st.markdown("#### 1. Demographics & School")
        c1, c2, c3 = st.columns(3)
        with c1:
            school = _select_with_labels(
                "School",
                CATEGORICAL_OPTIONS["school"],
                VALUE_LABELS["school"],
                key="input_school",
            )
            address = _select_with_labels(
                "Home Address Type",
                CATEGORICAL_OPTIONS["address"],
                VALUE_LABELS["address"],
                key="input_address",
            )
            reason = _select_with_labels(
                "Reason for Choosing School",
                CATEGORICAL_OPTIONS["reason"],
                VALUE_LABELS["reason"],
                key="input_reason",
            )
        with c2:
            sex = _select_with_labels(
                "Sex",
                CATEGORICAL_OPTIONS["sex"],
                VALUE_LABELS["sex"],
                key="input_sex",
            )
            famsize = _select_with_labels(
                "Family Size",
                CATEGORICAL_OPTIONS["famsize"],
                VALUE_LABELS["famsize"],
                key="input_famsize",
            )
            guardian = _select_with_labels(
                "Primary Guardian",
                CATEGORICAL_OPTIONS["guardian"],
                VALUE_LABELS["guardian"],
                key="input_guardian",
            )
        with c3:
            age_min, age_max = NUMERIC_RANGES["age"]
            age = st.number_input(
                "Age (years)",
                min_value=age_min,
                max_value=age_max,
                step=1,
                key="input_age",
                help=f"Valid range: {age_min}–{age_max} years.",
            )
            Pstatus = _select_with_labels(
                "Parents' Cohabitation Status",
                CATEGORICAL_OPTIONS["Pstatus"],
                VALUE_LABELS["Pstatus"],
                key="input_Pstatus",
            )
            traveltime = _select_with_labels(
                "Home-to-School Travel Time",
                (1, 2, 3, 4),
                VALUE_LABELS["traveltime"],
                key="input_traveltime",
            )

        st.divider()

        # Section 2: Family Background (7 features)
        st.markdown("#### 2. Family Background & Home Environment")
        c1, c2, c3 = st.columns(3)
        with c1:
            Medu = _select_with_labels(
                "Mother's Education",
                (0, 1, 2, 3, 4),
                VALUE_LABELS["education"],
                key="input_Medu",
            )
            Fedu = _select_with_labels(
                "Father's Education",
                (0, 1, 2, 3, 4),
                VALUE_LABELS["education"],
                key="input_Fedu",
            )
        with c2:
            Mjob = _select_with_labels(
                "Mother's Job",
                CATEGORICAL_OPTIONS["Mjob"],
                VALUE_LABELS["Mjob"],
                key="input_Mjob",
            )
            Fjob = _select_with_labels(
                "Father's Job",
                CATEGORICAL_OPTIONS["Fjob"],
                VALUE_LABELS["Fjob"],
                key="input_Fjob",
            )
        with c3:
            famrel = _select_with_labels(
                "Family Relationship Quality",
                (1, 2, 3, 4, 5),
                VALUE_LABELS["scale_quality"],
                key="input_famrel",
            )
            sub_a, sub_b = st.columns(2)
            with sub_a:
                nursery = _select_with_labels(
                    "Attended Nursery",
                    CATEGORICAL_OPTIONS["nursery"],
                    VALUE_LABELS["yesno"],
                    key="input_nursery",
                )
            with sub_b:
                internet = _select_with_labels(
                    "Internet Access",
                    CATEGORICAL_OPTIONS["internet"],
                    VALUE_LABELS["yesno"],
                    key="input_internet",
                )

        st.divider()

        # Section 3: Academics & Support (8 features)
        st.markdown("#### 3. Academics, Attendance & Support")
        c1, c2, c3 = st.columns(3)
        with c1:
            studytime = _select_with_labels(
                "Weekly Study Time",
                (1, 2, 3, 4),
                VALUE_LABELS["studytime"],
                key="input_studytime",
            )
            schoolsup = _select_with_labels(
                "Extra School Support",
                CATEGORICAL_OPTIONS["schoolsup"],
                VALUE_LABELS["yesno"],
                key="input_schoolsup",
                help_text="Extra educational support provided by the school.",
            )
            activities = _select_with_labels(
                "Extra-Curricular Activities",
                CATEGORICAL_OPTIONS["activities"],
                VALUE_LABELS["yesno"],
                key="input_activities",
            )
        with c2:
            failures = _select_with_labels(
                "Past Class Failures",
                (0, 1, 2, 3),
                VALUE_LABELS["failures"],
                key="input_failures",
            )
            famsup = _select_with_labels(
                "Family Educational Support",
                CATEGORICAL_OPTIONS["famsup"],
                VALUE_LABELS["yesno"],
                key="input_famsup",
            )
            higher = _select_with_labels(
                "Wants Higher Education",
                CATEGORICAL_OPTIONS["higher"],
                VALUE_LABELS["yesno"],
                key="input_higher",
            )
        with c3:
            abs_min, abs_max = NUMERIC_RANGES["absences"]
            absences = st.number_input(
                "School Absences (count)",
                min_value=abs_min,
                max_value=abs_max,
                step=1,
                key="input_absences",
                help="Official UCI range: 0–93 (observed max in student-mat.csv is 75).",
            )
            paid = _select_with_labels(
                "Extra Paid Math Classes",
                CATEGORICAL_OPTIONS["paid"],
                VALUE_LABELS["yesno"],
                key="input_paid",
            )

        st.divider()

        # Section 4: Lifestyle & Well-Being (6 features)
        st.markdown("#### 4. Lifestyle & Well-Being")
        c1, c2, c3 = st.columns(3)
        with c1:
            romantic = _select_with_labels(
                "In a Romantic Relationship",
                CATEGORICAL_OPTIONS["romantic"],
                VALUE_LABELS["yesno"],
                key="input_romantic",
            )
            Dalc = _select_with_labels(
                "Workday Alcohol Consumption",
                (1, 2, 3, 4, 5),
                VALUE_LABELS["scale_low_high"],
                key="input_Dalc",
            )
        with c2:
            freetime = _select_with_labels(
                "Free Time After School",
                (1, 2, 3, 4, 5),
                VALUE_LABELS["scale_low_high"],
                key="input_freetime",
            )
            Walc = _select_with_labels(
                "Weekend Alcohol Consumption",
                (1, 2, 3, 4, 5),
                VALUE_LABELS["scale_low_high"],
                key="input_Walc",
            )
        with c3:
            goout = _select_with_labels(
                "Going Out with Friends",
                (1, 2, 3, 4, 5),
                VALUE_LABELS["scale_low_high"],
                key="input_goout",
            )
            health = _select_with_labels(
                "Current Health Status",
                (1, 2, 3, 4, 5),
                VALUE_LABELS["scale_quality"],
                key="input_health",
            )

        st.write("")
        submitted = st.form_submit_button(
            "Predict Performance",
            type="primary",
            width="stretch",
        )

    student_data = {
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences,
    }
    return submitted, student_data


def render_prediction_results(result: dict[str, Any]) -> None:
    """Display the polished prediction results dashboard."""
    st.markdown("---")
    st.markdown("### Prediction Results Dashboard")

    label = result["label"]
    pass_prob = result["pass_probability"]
    fail_prob = result["fail_probability"]
    risk_tier = result["risk_tier"]
    cleaned = result["cleaned_input"]

    if label == "PASS":
        st.markdown(
            f'<div class="result-banner-pass">'
            f'<p class="result-title">Predicted Outcome: PASS</p>'
            f'<p class="result-subtitle">'
            f"Estimated likelihood of passing Mathematics (final grade G3 &ge; 10): "
            f"<strong>{pass_prob * 100:.1f}%</strong> &bull; Estimated fail probability: "
            f"<strong>{fail_prob * 100:.1f}%</strong>"
            f"</p></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="result-banner-fail">'
            f'<p class="result-title">Predicted Outcome: FAIL</p>'
            f'<p class="result-subtitle">'
            f"Estimated likelihood of failing Mathematics (final grade G3 &lt; 10): "
            f"<strong>{fail_prob * 100:.1f}%</strong> &bull; Estimated pass probability: "
            f"<strong>{pass_prob * 100:.1f}%</strong>. Early academic support is recommended."
            f"</p></div>",
            unsafe_allow_html=True,
        )

    # Top KPI row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Prediction", label)
    m2.metric("Pass Probability", f"{pass_prob * 100:.1f}%")
    m3.metric("Fail Probability", f"{fail_prob * 100:.1f}%")
    m4.metric("Estimated Risk Tier", risk_tier)

    # Visual probability breakdown + factor summary
    left, right = st.columns([1.25, 1.0])
    with left:
        st.markdown("#### Probability Breakdown")
        fig = create_probability_chart(pass_prob, fail_prob)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption(
            "Pass Likelihood Progress Bar (classification threshold = 50%):"
        )
        st.progress(pass_prob, text=f"Pass probability: {pass_prob * 100:.1f}%")

    with right:
        st.markdown("#### Observable Profile Factors")
        risks, strengths = extract_profile_factors(cleaned)
        if risks:
            st.markdown("**Risk indicators:**")
            for item in risks:
                st.markdown(f"- {item}")
        if strengths:
            st.markdown("**Protective strengths:**")
            for item in strengths:
                st.markdown(f"- {item}")
        if not risks and not strengths:
            st.info("No extreme risk or protective indicators stood out.")

    # Study improvement suggestions
    st.markdown("#### Personalized Study Improvement Suggestions")
    suggestions = generate_study_suggestions(cleaned, label, fail_prob)
    for item in suggestions:
        priority = item["priority"]
        if priority == "High":
            card_cls, badge_cls = "suggestion-card-high", "badge-high"
        elif priority == "Medium":
            card_cls, badge_cls = "suggestion-card-medium", "badge-medium"
        elif priority == "Keep Going":
            card_cls, badge_cls = "suggestion-card-keep", "badge-keep"
        else:
            card_cls, badge_cls = "", "badge-low"

        st.markdown(
            f'<div class="suggestion-card {card_cls}">'
            f'<span class="badge {badge_cls}">{priority}</span>'
            f"<strong>{item['area']}</strong>"
            f'<div style="margin-top:0.28rem;color:#334155;font-size:0.92rem;">'
            f"{item['tip']}</div></div>",
            unsafe_allow_html=True,
        )

    # Full input summary table
    with st.expander("View Submitted Student Profile (All 30 Input Features)"):
        summary_df = pd.DataFrame(
            [{"Feature": feat, "Value": str(cleaned[feat])} for feat in EXPECTED_FEATURES]
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)

    st.info(
        "**Reminder:** These results are **educational estimates, not guarantees**. "
        "Model predictions reflect statistical patterns from a small historical cohort "
        "and should only be used to inform supportive advising and study planning."
    )


def render_model_dashboard(
    model_meta: dict[str, Any],
    prep_meta: dict[str, Any],
    eval_df: pd.DataFrame | None,
    eval_json: dict[str, Any],
) -> None:
    """Render evaluation metrics, comparison charts, and EDA visualizations."""
    st.markdown("### Model Performance & Exploratory Data Dashboard")

    raw_shape = prep_meta.get("raw_shape", [395, 33])
    input_count = prep_meta.get("input_feature_count", 30)
    overall_dist = prep_meta.get("class_distribution", {}).get("overall", {})
    pass_pct = overall_dist.get("Pass (1)", {}).get("percentage", 67.09)
    fail_pct = overall_dist.get("Fail (0)", {}).get("percentage", 32.91)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Students", f"{raw_shape[0]}")
    k2.metric("Input Features", f"{input_count}", help="G1, G2, and G3 excluded")
    k3.metric("Pass Rate (G3 ≥ 10)", f"{pass_pct:.1f}%")
    k4.metric("Fail Rate (G3 < 10)", f"{fail_pct:.1f}%")

    if model_meta:
        st.success(
            f"**Selected Model:** {model_meta.get('selected_model', 'Logistic Regression')} — "
            f"{model_meta.get('selection_rationale', '')}"
        )

    st.markdown("#### Classifier Comparison Table (Test Set, n = 79)")
    if eval_df is not None and not eval_df.empty:
        display_cols = [
            "model",
            "train_accuracy",
            "test_accuracy",
            "test_precision_pass",
            "test_recall_pass",
            "test_f1_pass",
            "test_roc_auc",
            "test_fail_recall",
            "test_macro_f1",
        ]
        available_cols = [c for c in display_cols if c in eval_df.columns]
        renamed = {
            "model": "Model",
            "train_accuracy": "Train Acc",
            "test_accuracy": "Test Acc",
            "test_precision_pass": "Precision (Pass)",
            "test_recall_pass": "Recall (Pass)",
            "test_f1_pass": "F1 (Pass)",
            "test_roc_auc": "ROC-AUC",
            "test_fail_recall": "Fail Recall",
            "test_macro_f1": "Macro F1",
        }
        st.dataframe(
            eval_df[available_cols].rename(columns=renamed),
            width="stretch",
            hide_index=True,
        )
    else:
        st.warning("Evaluation summary table (`reports/model_evaluation.csv`) was not found.")

    st.markdown("#### Evaluation Figures")
    _show_figure("model_comparison.png", "Model Performance Comparison (Test Set, n = 79)")
    c1, c2 = st.columns([1.35, 1.0])
    with c1:
        _show_figure("confusion_matrices.png", "Confusion Matrices (Test Set, n = 79)")
    with c2:
        _show_figure("roc_curves.png", "ROC Curves (Test Set, n = 79)")

    st.divider()
    st.markdown("#### Exploratory Data Analysis (EDA) Figures")
    r1a, r1b = st.columns(2)
    with r1a:
        _show_figure("g3_grade_distribution.png", "Distribution of Final Grades (G3)")
    with r1b:
        _show_figure("target_class_distribution.png", "Target Class Distribution (Pass vs Fail)")

    r2a, r2b = st.columns(2)
    with r2a:
        _show_figure(
            "pass_rate_by_failures_and_studytime.png",
            "Pass Rate by Past Failures and Weekly Study Time",
        )
    with r2b:
        _show_figure("absences_by_performance.png", "School Absences by Performance")

    _show_figure("categorical_pass_rates.png", "Pass Rate Across Selected Student Attributes")

    r3a, r3b = st.columns(2)
    with r3a:
        _show_figure(
            "numerical_correlation_with_target.png",
            "Numerical Feature Correlations with Pass/Fail (No G1/G2/G3)",
        )
    with r3b:
        _show_figure(
            "numerical_correlation_heatmap.png",
            "Numerical Feature Correlation Matrix (No G1/G2/G3)",
        )


def _show_figure(filename: str, caption: str) -> None:
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Figure not found: `reports/figures/{filename}`")


def render_about_tab() -> None:
    st.markdown("### About This Project")
    st.markdown(
        """
        The **Student Performance Prediction System** is a machine learning web application
        built with **Python, Pandas, NumPy, Scikit-learn, Matplotlib, and Streamlit**.
        It estimates whether a secondary-school Mathematics student is likely to **PASS**
        (`G3 >= 10`) or **FAIL** (`G3 < 10`) using **30 demographic, family, academic, and
        lifestyle features** available *before* period exams.

        #### Workflow
        1. **Raw Dataset:** Unmodified UCI Student Performance Mathematics dataset (`data/raw/student-mat.csv`, 395 students, 33 columns).
        2. **Preprocessing (`src/data_preprocessing.py`):** Builds the binary Pass/Fail target, excludes `G1`, `G2`, and `G3` to prevent data leakage, applies a stratified 80/20 split (`random_state=42`), imputes/scales numerical features, and one-hot encodes categorical features on the training set only.
        3. **Training & Selection (`src/train.py`):** Evaluates Logistic Regression, Random Forest, and Decision Tree using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Fail-class recall alongside 5-fold stratified training CV. Saves the selected pipeline to `models/best_model.joblib`.
        4. **Inference & Dashboard (`src/predict.py`, `app.py`):** Validates all 30 inputs, produces Pass/Fail estimates and probabilities, and surfaces actionable study suggestions.
        """
    )

    st.markdown("### Key Limitations")
    st.markdown(
        """
        - **No prior grade features (`G1`, `G2`):** Excluding earlier exam grades avoids data leakage and enables early-term risk screening, but lowers predictive accuracy because demographic and behavioral features alone carry weaker signal.
        - **Moderate accuracy vs. majority baseline:** On this split, `67.1%` of students pass. A naive rule that always predicts PASS would achieve `67.1%` accuracy; the selected Logistic Regression model reaches **`65.8%` accuracy**, **`0.761` F1-score**, and **`0.589` test ROC-AUC** (`0.683 ± 0.044` in 5-fold training CV).
        - **Limited Fail-class recall:** At the default 50% threshold, Logistic Regression identifies **34.6% (9 of 26)** of failing students on the test set (compared to 15.4% for Random Forest and 50.0% for Decision Tree). A PASS prediction does **not** rule out academic struggle.
        - **Small sample & split variance:** With `395` total rows (`79` test samples, `26` Fail), single-split metrics shift noticeably when just a few students change outcome.
        - **Generalizability:** Data come from two secondary schools in Portugal (Mathematics only). Patterns may not generalize directly to other regions, age groups, curricula, or subjects.
        - **Zero-grade ambiguity:** `38` students in `student-mat.csv` have `G3 = 0`, which can blend academic failure with dropouts or missed final exams.
        """
    )

    st.warning(
        "**Responsible Use & Disclaimer:** All predictions and study suggestions shown "
        "in this app are **educational estimates, not guarantees**. They are intended "
        "solely for learning, exploration, and supporting early human advising—never for "
        "automated grading, placement, or punitive decisions."
    )

    st.markdown("### Dataset Citation & License")
    st.markdown(
        """
        - **Source:** [UCI Machine Learning Repository — Student Performance (ID 320)](https://archive.ics.uci.edu/dataset/320/student+performance)
        - **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
        - **Citation:** Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T
        - **Paper:** Cortez, P., & Silva, A. M. G. (2008). Using data mining to predict secondary school student performance. *Proceedings of FUBUTEC 2008*, pp. 5–12. EUROSIS.
        """
    )


# ---------------------------------------------------------------------------
# Main app entry point
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    # Load model & supporting metadata safely
    model_load_error: str | None = None
    model: Any = None
    try:
        model = get_cached_model()
    except Exception as exc:
        model_load_error = str(exc)

    model_meta = load_model_metadata(DEFAULT_METADATA_PATH)
    prep_meta = get_cached_json(str(PREP_METADATA_PATH))
    eval_df = get_cached_csv(str(EVAL_CSV_PATH))
    eval_json = get_cached_json(str(EVAL_JSON_PATH))

    render_sidebar(model_meta)

    # Hero header
    st.markdown(
        '<div class="hero-card">'
        "<h1>🎓 Student Performance Prediction System</h1>"
        "<p>Early-term Mathematics Pass/Fail estimation using 30 demographic, family, "
        "academic, and lifestyle factors — powered by Scikit-learn with leak-free "
        "preprocessing.</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="disclaimer-strip">'
        "<strong>Note:</strong> Predictions generated by this tool are "
        "<strong>educational estimates, not guarantees</strong>. Use them to guide "
        "supportive study planning alongside educator judgment."
        "</div>",
        unsafe_allow_html=True,
    )

    tab_predict, tab_dashboard, tab_about = st.tabs(
        ["Predict Performance", "Model & Data Dashboard", "About & Limitations"]
    )

    with tab_predict:
        if model_load_error:
            st.error(
                f"Unable to load the trained model (`models/best_model.joblib`).\n\n"
                f"**Details:** {model_load_error}"
            )
            st.stop()

        submitted, student_data = render_input_form()
        if submitted:
            cleaned, errors = validate_student_input(student_data)
            if errors:
                st.error(
                    "Please fix the following input validation issues before predicting:\n\n- "
                    + "\n- ".join(errors)
                )
            else:
                try:
                    result = predict_student_performance(cleaned, model)
                    st.session_state["last_result"] = result
                except ValueError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(
                        f"An unexpected error occurred while generating the prediction: {exc}"
                    )

        if st.session_state.get("last_result") is not None:
            render_prediction_results(st.session_state["last_result"])

    with tab_dashboard:
        render_model_dashboard(model_meta, prep_meta, eval_df, eval_json)

    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
