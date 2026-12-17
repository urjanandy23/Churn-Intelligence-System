"""Trains the churn classifier, evaluates it honestly, and saves model, metadata and metrics."""
import hashlib
import json
import logging
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import config
from src.data import CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS, TARGET_COL

log = logging.getLogger(__name__)


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("num", "passthrough", NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5,
        class_weight="balanced", random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def split(df: pd.DataFrame):
    """Stratified 80/20 split; the same split is reused for SHAP plots."""
    return train_test_split(df[FEATURE_COLS], df[TARGET_COL], test_size=0.2,
                            random_state=config.RANDOM_STATE, stratify=df[TARGET_COL])


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train(df: pd.DataFrame) -> Pipeline:
    X_train, X_test, y_train, y_test = split(df)
    pipe = build_pipeline()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, y_pred, target_names=["Stayed", "Churned"],
                                   output_dict=True)

    metrics = {
        "rows": int(len(df)),
        "churn_rate": round(float(df[TARGET_COL].mean()), 4),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
        "cv_roc_auc_std": round(float(cv_auc.std()), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "per_class": {k: {m: round(float(v), 4) for m, v in report[k].items()}
                      for k in ["Stayed", "Churned"]},
        "confusion_matrix": {"labels": ["Stayed", "Churned"],
                             "rows_actual_cols_predicted":
                                 confusion_matrix(y_test, y_pred).tolist()},
        "threshold": 0.5,
    }
    log.info("CV ROC-AUC %.4f +/- %.4f | test ROC-AUC %.4f | test accuracy %.4f",
             metrics["cv_roc_auc_mean"], metrics["cv_roc_auc_std"],
             metrics["test_roc_auc"], metrics["test_accuracy"])
    print(classification_report(y_test, y_pred, target_names=["Stayed", "Churned"]))

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, config.MODEL_PATH)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "library_versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                             "numpy": np.__version__, "joblib": joblib.__version__},
        "raw_data_sha256": sha256_file(config.RAW_DATA_PATH),
        "model_sha256": sha256_file(config.MODEL_PATH),
        "features": FEATURE_COLS,
        "random_state": config.RANDOM_STATE,
    }
    config.MODEL_META_PATH.write_text(json.dumps(meta, indent=2))
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    log.info("Saved model -> %s, metrics -> %s", config.MODEL_PATH, config.METRICS_PATH)
    return pipe


def load_or_train(df: pd.DataFrame) -> Pipeline:
    """Loads the saved model only if the data and model file hashes match the metadata."""
    reason = None
    if not config.MODEL_PATH.exists() or not config.MODEL_META_PATH.exists():
        reason = "model or metadata file missing"
    else:
        meta = json.loads(config.MODEL_META_PATH.read_text())
        if sha256_file(config.RAW_DATA_PATH) != meta.get("raw_data_sha256"):
            reason = "raw CSV SHA-256 does not match metadata"
        elif sha256_file(config.MODEL_PATH) != meta.get("model_sha256"):
            reason = "model file SHA-256 does not match metadata"

    if reason:
        print(f"Retraining model: {reason}")
        return train(df)

    # joblib.load unpickles the file, and unpickling can execute arbitrary code.
    # We only reach this line after the file's SHA-256 matched the hash we recorded at training.
    print("Loaded model: SHA-256 checks passed (data and model file verified)")
    return joblib.load(config.MODEL_PATH)
