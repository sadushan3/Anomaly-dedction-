import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("shap_explainer.py started", flush=True)

import joblib
import pandas as pd
import numpy as np

from config.config import OUTPUT_DIR, MODEL_DIR, XS_COLS
from src.utils import log, log_error, save_csv


def get_shap_feature_columns(df):
    engineered_cols = [
        col for col in df.columns
        if "_roll_mean" in col or "_roll_std" in col or "_delta" in col
    ]

    residual_cols = [
        col for col in df.columns
        if col.startswith("residual_")
        and col not in ["residual_threshold", "residual_anomaly"]
    ]

    feature_cols = XS_COLS + engineered_cols + residual_cols + ["residual_magnitude"]
    feature_cols = list(dict.fromkeys([col for col in feature_cols if col in df.columns]))

    log(f"SHAP feature count: {len(feature_cols)}")
    print("First 20 SHAP features:", feature_cols[:20], flush=True)

    return feature_cols


def run_shap_explanation(model, df, feature_cols, sample_size=1000):
    log("run_shap_explanation started")

    try:
        import shap
    except ImportError:
        raise ImportError(
            "SHAP is not installed. Run: pip install shap"
        )

    df_sample = df[feature_cols].copy()

    if len(df_sample) > sample_size:
        df_sample = df_sample.sample(n=sample_size, random_state=42)
        log(f"Sampled {sample_size} rows for SHAP")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(df_sample)

    shap_array = np.array(shap_values)

    if shap_array.ndim == 3:
        shap_array = shap_array[0]

    mean_abs_shap = np.abs(shap_array).mean(axis=0)

    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap
    }).sort_values(by="mean_abs_shap", ascending=False)

    log("Top SHAP features:")
    print(importance_df.head(20), flush=True)

    return importance_df


if __name__ == "__main__":
    try:
        print("RUNNING shap_explainer.py DIRECTLY", flush=True)

        input_path = OUTPUT_DIR / "anomaly" / "isolation_forest_results.csv"
        model_path = MODEL_DIR / "isolation_forest.pkl"

        if not input_path.exists():
            raise FileNotFoundError(
                f"{input_path} not found. Run isolation_forest.py first."
            )

        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} not found. Run isolation_forest.py first."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded Isolation Forest results. Shape: {df.shape}")

        model = joblib.load(model_path)
        log("Isolation Forest model loaded")

        feature_cols = get_shap_feature_columns(df)

        shap_importance = run_shap_explanation(
            model=model,
            df=df,
            feature_cols=feature_cols,
            sample_size=1000
        )

        save_csv(
            shap_importance,
            OUTPUT_DIR / "explanations" / "shap_feature_importance.csv",
            "SHAP feature importance"
        )

        print("\nSUCCESS: shap_explainer.py completed", flush=True)
        print(shap_importance.head(10), flush=True)

    except Exception as e:
        log_error(e)