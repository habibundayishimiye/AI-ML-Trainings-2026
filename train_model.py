"""Educational example only: synthetic data, not a real-world air-quality alert."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "air_quality_clean.csv"
OUTPUT = ROOT / "artifacts"
FEATURES_NUM = ["pm25_today", "temperature_c", "humidity_pct", "wind_kmh"]
FEATURES_CAT = ["region"]
TARGET = "high_risk_next_day"


def build_pipeline():
    numerical = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numbers", numerical, FEATURES_NUM),
        ("categories", categorical, FEATURES_CAT),
    ])
    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(max_iter=1200, random_state=17)),
    ])


def chronological_splits(df):
    dates = sorted(df["day"].unique())
    cut1 = max(1, int(len(dates) * 0.7))
    cut2 = max(cut1 + 1, int(len(dates) * 0.85))
    train = df[df["day"].isin(dates[:cut1])].copy()
    val = df[df["day"].isin(dates[cut1:cut2])].copy()
    test = df[df["day"].isin(dates[cut2:])].copy()
    return train, val, test


def report(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def main():
    df = pd.read_csv(DATA, parse_dates=["day"])
    train, val, test = chronological_splits(df)
    features = FEATURES_NUM + FEATURES_CAT
    model = build_pipeline()
    model.fit(train[features], train[TARGET])
    val_pred = (model.predict_proba(val[features])[:, 1] >= 0.5).astype(int)
    test_pred = (model.predict_proba(test[features])[:, 1] >= 0.5).astype(int)
    OUTPUT.mkdir(exist_ok=True)
    joblib.dump(model, OUTPUT / "model.joblib")
    info = {
        "model_version": "synthetic-demo-v1",
        "decision_threshold": 0.5,
        "positive_label": "High risk",
        "negative_label": "Normal risk",
        "features": features,
        "dataset": "synthetic practice data; not validated for public use",
        "train_rows": len(train),
        "validation_rows": len(val),
        "test_rows": len(test),
        "validation_metrics": report(val[TARGET], val_pred),
        "test_metrics": report(test[TARGET], test_pred),
    }
    (OUTPUT / "metadata.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
