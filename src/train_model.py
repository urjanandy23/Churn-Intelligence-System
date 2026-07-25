"""Trains a churn classifier and saves it + the fitted preprocessing pipeline."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUM_COLS = ["tenure_months", "monthly_charges", "total_charges", "price_increase_flag",
            "usage_change_pct", "num_complaints_60d", "support_calls", "satisfaction_score"]
CAT_COLS = ["contract_type", "payment_method"]
FEATURE_COLS = NUM_COLS + CAT_COLS
MODEL_PATH = "outputs/models/churn_model.joblib"


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("num", "passthrough", NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5,
        random_state=42, class_weight="balanced", n_jobs=-1,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def train(df: pd.DataFrame):
    X, y = df[FEATURE_COLS], df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    print("\n=== MODEL PERFORMANCE ===")
    print(classification_report(y_test, y_pred, target_names=["Stayed", "Churned"]))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.3f}")

    joblib.dump(pipe, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")
    return pipe, (X_test, y_test)


if __name__ == "__main__":
    data = pd.read_csv("data/customers.csv")
    import os
    os.makedirs("outputs/models", exist_ok=True)
    train(data)
