import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="HF Readmission Risk",
    page_icon="🫀",
    layout="wide",
)

MODEL_DIR = Path("models")
INCOME_MAP = {"Low": 1, "Medium": 2, "High": 3}


@st.cache_resource
def load_artifacts():
    return (
        joblib.load(MODEL_DIR / "calibrated_lr.pkl"),
        joblib.load(MODEL_DIR / "uncalibrated_lr.pkl"),
        joblib.load(MODEL_DIR / "metadata.pkl"),
    )


def add_engineered_features(X):
    X = X.copy()
    X["polypharmacy_count"]  = X["ace_inhibitor"] + X["beta_blocker"] + X["diuretic"]
    X["low_adherence_flag"]  = (X["adherence_score"] < 0.5).astype(int)
    X["adherence_x_income"]  = X["adherence_score"] * X["income_level"].map(INCOME_MAP)
    X["bnp_x_age"]           = X["bnp"] * X["age"]
    return X


PRESETS = {
    "typical": {
        "age": 65, "gender": "Male", "bmi": 28.0, "bnp": 400, "sodium": 138.0,
        "creatinine": 1.2, "systolic_bp": 130, "heart_rate": 79,
        "ace_inhibitor": True, "beta_blocker": True, "diuretic": False,
        "adherence_score": 0.70, "income_level": "Medium",
        "distance_to_hospital_km": 25.0,
    },
    "high": {
        "age": 82, "gender": "Female", "bmi": 32.0, "bnp": 950, "sodium": 134.0,
        "creatinine": 1.8, "systolic_bp": 105, "heart_rate": 95,
        "ace_inhibitor": False, "beta_blocker": False, "diuretic": True,
        "adherence_score": 0.40, "income_level": "Low",
        "distance_to_hospital_km": 40.0,
    },
    "low": {
        "age": 50, "gender": "Male", "bmi": 25.0, "bnp": 180, "sodium": 140.0,
        "creatinine": 0.9, "systolic_bp": 120, "heart_rate": 72,
        "ace_inhibitor": True, "beta_blocker": True, "diuretic": True,
        "adherence_score": 0.95, "income_level": "High",
        "distance_to_hospital_km": 10.0,
    },
}


def init_state():
    for k, v in PRESETS["typical"].items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


init_state()
calibrated, uncalibrated, meta = load_artifacts()

st.title("🫀 Heart Failure 30-Day Readmission Risk")
st.caption(
    "Calibrated logistic regression with engineered features. "
    "Test ROC-AUC = 0.690, Brier = 0.218. "
    f"Population base rate = {meta['training_rate']:.1%} on {3000:,} patients. "
    "**Demonstration only — not validated for clinical use.**"
)

c1, c2, c3, _ = st.columns([1, 1, 1, 3])
with c1:
    if st.button("🧍 Typical patient", use_container_width=True):
        apply_preset("typical"); st.rerun()
with c2:
    if st.button("⚠️ High-risk example", use_container_width=True):
        apply_preset("high"); st.rerun()
with c3:
    if st.button("✅ Low-risk example", use_container_width=True):
        apply_preset("low"); st.rerun()

st.sidebar.header("Patient profile")

st.sidebar.subheader("Demographics")
st.sidebar.slider("Age (years)", 40, 90, key="age")
st.sidebar.selectbox("Gender", ["Male", "Female"], key="gender")
st.sidebar.selectbox("Income level", ["Low", "Medium", "High"], key="income_level")
st.sidebar.slider("Distance to hospital (km)", 1.0, 50.0, step=0.5, key="distance_to_hospital_km")

st.sidebar.subheader("Vital signs")
st.sidebar.slider("BMI", 15.0, 45.0, step=0.1, key="bmi")
st.sidebar.slider("Systolic BP (mmHg)", 60, 200, key="systolic_bp")
st.sidebar.slider("Heart rate (bpm)", 40, 150, key="heart_rate")

st.sidebar.subheader("Labs")
st.sidebar.slider("BNP (pg/mL)", 50, 1500, key="bnp")
st.sidebar.slider("Sodium (mEq/L)", 125.0, 150.0, step=0.1, key="sodium")
st.sidebar.slider("Creatinine (mg/dL)", 0.5, 3.0, step=0.05, key="creatinine")

st.sidebar.subheader("Treatment")
st.sidebar.checkbox("ACE inhibitor", key="ace_inhibitor")
st.sidebar.checkbox("Beta-blocker",  key="beta_blocker")
st.sidebar.checkbox("Diuretic",      key="diuretic")
st.sidebar.slider("Adherence score (0–1)", 0.0, 1.0, step=0.05, key="adherence_score")

patient = pd.DataFrame([{
    "age":            st.session_state.age,
    "gender":         st.session_state.gender,
    "bmi":            st.session_state.bmi,
    "bnp":            st.session_state.bnp,
    "sodium":         st.session_state.sodium,
    "creatinine":     st.session_state.creatinine,
    "systolic_bp":    st.session_state.systolic_bp,
    "heart_rate":     st.session_state.heart_rate,
    "ace_inhibitor":  int(st.session_state.ace_inhibitor),
    "beta_blocker":   int(st.session_state.beta_blocker),
    "diuretic":       int(st.session_state.diuretic),
    "adherence_score":         st.session_state.adherence_score,
    "income_level":            st.session_state.income_level,
    "distance_to_hospital_km": st.session_state.distance_to_hospital_km,
}])
patient_eng = add_engineered_features(patient)
prob = float(calibrated.predict_proba(patient_eng)[0, 1])

if   prob < 0.30: tier, tier_color = "LOW",    "#2E7D32"
elif prob < 0.55: tier, tier_color = "MEDIUM", "#F9A825"
else:             tier, tier_color = "HIGH",   "#C62828"

left, right = st.columns([1, 1.4])

with left:
    st.markdown(
        f"<div style='font-size:5rem; font-weight:700; line-height:1; color:{tier_color}'>{prob:.0%}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='color:gray; margin-top:-0.5rem; font-size:1.1rem;'>30-day readmission probability</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<h2 style='color:{tier_color}; margin-top:0.5rem;'>{tier} RISK</h2>",
        unsafe_allow_html=True,
    )
    st.caption(f"Population baseline: {meta['training_rate']:.1%}")

    st.markdown("### Recommended action")
    if tier == "HIGH":
        st.error(
            "**Intensive intervention.** Schedule post-discharge follow-up call within 48h. "
            "Refer to HF nurse case manager. Verify medication reconciliation. "
            "Consider transport/social work support if barriers identified."
        )
    elif tier == "MEDIUM":
        st.warning(
            "**Enhanced follow-up.** Outpatient visit at 7–14 days. "
            "HF self-care education materials. Phone check-in for adherence at week 1."
        )
    else:
        st.success(
            "**Routine care.** Standard outpatient follow-up at 30 days. "
            "Monitor for adherence drift and weight changes."
        )

with right:
    st.subheader("Why this prediction?")
    st.caption(
        "Each bar shows how a feature pushed this patient's risk **above** (red) or "
        "**below** (green) the population average. Computed as coefficient × "
        "(patient value − population mean), which is the SHAP value for a linear model."
    )

    prep = uncalibrated.named_steps["prep"]
    clf = uncalibrated.named_steps["clf"]
    x_transformed = prep.transform(patient_eng)[0]
    contributions = clf.coef_[0] * (x_transformed - meta["transformed_mean"])

    contrib_df = pd.DataFrame({
        "feature": meta["feature_names"],
        "contribution": contributions,
    })
    contrib_df = contrib_df.reindex(
        contrib_df["contribution"].abs().sort_values(ascending=True).index
    ).tail(10)

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#C62828" if c > 0 else "#2E7D32" for c in contrib_df["contribution"]]
    ax.barh(contrib_df["feature"], contrib_df["contribution"], color=colors, edgecolor="black")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Contribution to log-odds (relative to population mean)")
    ax.set_title("Top 10 features driving this patient's prediction")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.markdown("---")

with st.expander("📊 Engineered features computed for this patient"):
    eng_cols = ["polypharmacy_count", "low_adherence_flag", "adherence_x_income", "bnp_x_age"]
    eng_view = patient_eng[eng_cols].T.rename(columns={0: "value"})
    st.dataframe(eng_view, use_container_width=False)
    st.caption(
        "These features are computed automatically from the raw inputs. "
        "`polypharmacy_count` = ACE + beta-blocker + diuretic. "
        "`low_adherence_flag` = 1 if adherence < 0.5. "
        "`adherence_x_income` = adherence × (Low=1, Medium=2, High=3). "
        "`bnp_x_age` = BNP × age."
    )

with st.expander("ℹ️ Model details & limitations"):
    st.markdown(f"""
**Algorithm.** Logistic regression with class-balanced weighting, calibrated via
isotonic regression with 5-fold cross-validation.

**Features.** 14 raw inputs (demographics, vital signs, labs, treatment, SDoH) plus
4 engineered features (polypharmacy count, low-adherence flag, adherence × income,
BNP × age).

**Test set performance** (held-out 600 patients, stratified split):
- ROC-AUC: **0.690**
- PR-AUC: **0.565**
- Brier score: **0.218** (vs. 0.224 uncalibrated → ~3% improvement)

**Risk tiers** are defined as:
- LOW: probability < 30%
- MEDIUM: 30%–55%
- HIGH: > 55%

**Limitations.**
- Trained on a synthetic dataset. Real-world performance will differ and the model
  must be re-validated before any clinical use.
- Moderate discrimination (AUC 0.69) — the model is best used for **risk
  stratification** (allocating finite outreach resources), not for individual
  treatment decisions.
- Subgroup performance varies; see the fairness audit (Section 11.9) of the
  analysis notebook for AUC by gender and income level.
- Adherence score is assumed pre-admission. If post-discharge data leak in, results
  are invalidated.

**Source code & analysis notebook** are in this repository.
""")
