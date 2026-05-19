import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("isolation_forest.py started", flush=True)

import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest

from config.config import PROCESSED_DIR, OUTPUT_DIR, MODEL_DIR, RANDOM_STATE, XS_COLS
from src.utils import log, log_error, save_csv


def build_anomaly_dataset_with_engineered_features(window_size=50):
    log("build_anomaly_dataset_with_engineered_features started")

    fe_path = PROCESSED_DIR / "feature_engineered_data.csv"
    residual_path = OUTPUT_DIR / "anomaly" / "residual_anomaly_results.csv"

    if not fe_path.exists():
        raise FileNotFoundError(
            f"{fe_path} not found. Run feature_engineering.py first."
        )

    if not residual_path.exists():
        raise FileNotFoundError(
            f"{residual_path} not found. Run residual_anomaly_detector.py first."
        )

    df_fe = pd.read_csv(fe_path)
    df_res = pd.read_csv(residual_path)

    log(f"Feature engineered data shape: {df_fe.shape}")
    log(f"Residual anomaly data shape: {df_res.shape}")

    df_fe = df_fe.iloc[window_size:].reset_index(drop=True)

    if len(df_fe) != len(df_res):
        raise ValueError(
            f"Length mismatch after alignment: feature_engineered={len(df_fe)}, residual={len(df_res)}"
        )

    # Start with feature engineered data, then add residual/anomaly columns
    df = df_fe.copy()

    cols_to_add = [
        col for col in df_res.columns
        if col.startswith("residual_")
        or col.startswith("expected_")
        or col in ["residual_magnitude", "residual_threshold", "residual_anomaly"]
    ]

    for col in cols_to_add:
        df[col] = df_res[col].values

    log(f"Merged anomaly dataset shape: {df.shape}")

    engineered_cols = [
        col for col in df.columns
        if "_roll_mean" in col or "_roll_std" in col or "_delta" in col
    ]

    log(f"Engineered feature count after merge: {len(engineered_cols)}")
    print("Sample engineered columns:", engineered_cols[:10], flush=True)

    save_csv(
        df,
        OUTPUT_DIR / "anomaly" / "anomaly_ready_with_features.csv",
        "Anomaly-ready dataset with engineered features"
    )

    return df


def get_anomaly_feature_columns(df):
    log("get_anomaly_feature_columns started")

    engineered_cols = [
        col for col in df.columns
        if "_roll_mean" in col or "_roll_std" in col or "_delta" in col
    ]

    residual_cols = [
        col for col in df.columns
        if col.startswith("residual_") and col not in ["residual_threshold", "residual_anomaly"]
    ]

    feature_cols = XS_COLS + engineered_cols + residual_cols + ["residual_magnitude"]
    feature_cols = list(dict.fromkeys([col for col in feature_cols if col in df.columns]))

    if not feature_cols:
        raise ValueError("No anomaly feature columns found.")

    log(f"Raw sensor feature count: {len([c for c in XS_COLS if c in df.columns])}")
    log(f"Engineered feature count: {len(engineered_cols)}")
    log(f"Residual feature count: {len(residual_cols)}")
    log(f"Total anomaly feature count: {len(feature_cols)}")

    print("First 20 anomaly features:", feature_cols[:20], flush=True)

    return feature_cols


def train_isolation_forest(df, feature_cols, save_output=True):
    log("train_isolation_forest started")
    log(f"Input shape: {df.shape}")
    log(f"Feature count: {len(feature_cols)}")

    df = df.copy()

    model = IsolationForest(
        n_estimators=150,
        contamination=0.02,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )

    log("Isolation Forest fitting started")
    model.fit(df[feature_cols])
    log("Isolation Forest fitting completed")

    df["iforest_score"] = -model.decision_function(df[feature_cols])
    df["iforest_anomaly"] = model.predict(df[feature_cols])
    df["iforest_anomaly"] = df["iforest_anomaly"].map({1: 0, -1: 1})

    log("Isolation Forest anomaly distribution:")
    print(df["iforest_anomaly"].value_counts(), flush=True)

    model_path = MODEL_DIR / "isolation_forest.pkl"
    joblib.dump(model, model_path)

    log(f"Isolation Forest model saved to: {model_path}")

    if save_output:
        save_csv(
            df,
            OUTPUT_DIR / "anomaly" / "isolation_forest_results.csv",
            "Isolation Forest results"
        )

    log("train_isolation_forest completed")
    return df, model


if __name__ == "__main__":
    try:
        print("RUNNING isolation_forest.py DIRECTLY", flush=True)

        df = build_anomaly_dataset_with_engineered_features(window_size=50)

        feature_cols = get_anomaly_feature_columns(df)

        df, model = train_isolation_forest(
            df=df,
            feature_cols=feature_cols,
            save_output=True
        )

        print("\nSUCCESS: isolation_forest.py completed", flush=True)
        print(df[["residual_magnitude", "iforest_score", "iforest_anomaly"]].head(), flush=True)

    except Exception as e:
        log_error(e)