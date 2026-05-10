import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("heart_failure_readmission_dataset.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

NUMERIC_FEATURES = [
    "age", "bmi", "bnp", "sodium", "creatinine", "systolic_bp", "heart_rate",
    "adherence_score", "distance_to_hospital_km",
    "polypharmacy_count", "adherence_x_income", "bnp_x_age",
]
BINARY_FEATURES = ["ace_inhibitor", "beta_blocker", "diuretic", "low_adherence_flag"]
CATEGORICAL_FEATURES = ["gender", "income_level"]
INCOME_MAP = {"Low": 1, "Medium": 2, "High": 3}


def add_engineered_features(X):
    X = X.copy()
    X["polypharmacy_count"]  = X["ace_inhibitor"] + X["beta_blocker"] + X["diuretic"]
    X["low_adherence_flag"]  = (X["adherence_score"] < 0.5).astype(int)
    X["adherence_x_income"]  = X["adherence_score"] * X["income_level"].map(INCOME_MAP)
    X["bnp_x_age"]           = X["bnp"] * X["age"]
    return X


def make_pipeline():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe",     OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_pipe,     NUMERIC_FEATURES),
        ("bin", "passthrough",    BINARY_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("prep", preprocess),
        ("clf",  LogisticRegression(max_iter=2000, class_weight="balanced",
                                    C=1.0, random_state=42)),
    ])


def main():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["patient_id", "readmitted_30d"])
    X["income_level"] = X["income_level"].astype(str)
    y = df["readmitted_30d"].astype(int)
    X_eng = add_engineered_features(X)

    print("Fitting uncalibrated LR (for per-patient explanations)...")
    uncalibrated = make_pipeline().fit(X_eng, y)
    joblib.dump(uncalibrated, MODEL_DIR / "uncalibrated_lr.pkl")

    print("Fitting calibrated LR (for predictions, isotonic, 5-fold CV)...")
    calibrated = CalibratedClassifierCV(make_pipeline(), method="isotonic", cv=5)
    calibrated.fit(X_eng, y)
    joblib.dump(calibrated, MODEL_DIR / "calibrated_lr.pkl")

    print("Saving metadata (feature names, population means, base rate)...")
    prep_fitted = uncalibrated.named_steps["prep"]
    X_transformed = prep_fitted.transform(X_eng)
    ohe = prep_fitted.named_transformers_["cat"].named_steps["ohe"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))

    metadata = {
        "numeric_features":    NUMERIC_FEATURES,
        "binary_features":     BINARY_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_names":       NUMERIC_FEATURES + BINARY_FEATURES + cat_names,
        "transformed_mean":    np.asarray(X_transformed.mean(axis=0)).ravel(),
        "income_map":          INCOME_MAP,
        "training_rate":       float(y.mean()),
    }
    joblib.dump(metadata, MODEL_DIR / "metadata.pkl")

    print(f"\nDone. Artifacts saved to {MODEL_DIR}/")
    print(f"  - calibrated_lr.pkl    (predictions)")
    print(f"  - uncalibrated_lr.pkl  (explanations)")
    print(f"  - metadata.pkl         (feature names, means, base rate)")
    print(f"\nTraining base rate: {y.mean():.3f}")


if __name__ == "__main__":
    main()
