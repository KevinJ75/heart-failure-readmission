# Heart Failure 30-Day Readmission Risk

**Live demo:** https://heart-failure-readmission.streamlit.app/

A calibrated logistic regression model that predicts the probability of 30-day
hospital readmission for heart failure patients, served as an interactive
Streamlit app with per-patient explanations.

> **Demonstration only — trained on synthetic data, not validated for clinical use.**

## What's in here

| File | Purpose |
|---|---|
| `streamlit_app.py` | Interactive dashboard: sliders for 14 patient inputs, calibrated probability, risk tier, and a per-feature contribution chart. |
| `train_model.py` | Trains and pickles the two logistic regression models plus metadata. |
| `eda_heart_failure.ipynb` | End-to-end analysis: EDA, model comparison, fairness audit, feature engineering, and calibration. |
| `heart_failure_readmission_dataset.csv` | Synthetic dataset, 3,000 patients × 16 columns. |
| `models/` | Pickled artifacts produced by `train_model.py`. |

## Modeling approach

- **Algorithm.** Logistic regression with class-balanced weighting, calibrated
  via isotonic regression with 5-fold cross-validation.
- **Features.** 14 raw inputs (demographics, vital signs, labs, treatment, SDoH)
  plus 4 engineered features:
  - `polypharmacy_count` = ACE inhibitor + beta-blocker + diuretic
  - `low_adherence_flag` = 1 if adherence score < 0.5
  - `adherence_x_income` = adherence × {Low: 1, Medium: 2, High: 3}
  - `bnp_x_age` = BNP × age
- **Two pickled models.** A *calibrated* model produces the headline probability;
  an *uncalibrated* twin exposes raw coefficients for the SHAP-equivalent
  per-patient contribution chart.

## Test set performance

Held-out 600 patients, stratified split:

| Metric | Value |
|---|---|
| ROC-AUC | 0.690 |
| PR-AUC | 0.565 |
| Brier score | 0.218 (vs. 0.224 uncalibrated, ~3% improvement) |
| Population base rate | 41.1% |

Discrimination is moderate. The model is intended for **risk stratification**
(allocating finite outreach resources), not individual treatment decisions.

## Risk tiers

| Tier | Probability | Recommended action |
|---|---|---|
| LOW | < 30% | Routine outpatient follow-up at 30 days. |
| MEDIUM | 30%–55% | Outpatient visit at 7–14 days, phone check-in for adherence. |
| HIGH | > 55% | 48-hour post-discharge call, HF nurse case manager, med reconciliation. |

These cutoffs are operational, not derived from the ROC curve.

## Run locally

```bash
pip install -r requirements.txt
python train_model.py        # regenerate pickles (optional — committed)
streamlit run streamlit_app.py
```

The app opens at `http://localhost:8501`.

## Limitations

- Trained on a synthetic dataset; real-world performance will differ.
- Subgroup performance varies — see the fairness audit (Section 11.9 of the
  notebook) for AUC by gender and income level.
- Adherence is assumed pre-admission; post-discharge data leakage would
  invalidate the model.
