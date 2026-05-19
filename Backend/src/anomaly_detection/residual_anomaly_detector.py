import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("residual_anomaly_detector.py started", flush=True)

import pandas as pd

from config.config import OUTPUT_DIR
from src.utils import log, log_error, save_csv


def detect_residual_anomalies(
    df,
    residual_col="residual_magnitude",
    percentile=99,
    save_output=True
):
    log("detect_residual_anomalies started")
    log(f"Input shape: {df.shape}")
    log(f"Residual column: {residual_col}")
    log(f"Percentile: {percentile}")

    df = df.copy()

    if residual_col not in df.columns:
        raise KeyError(f"Missing residual column: {residual_col}")

    threshold = df[residual_col].quantile(percentile / 100)

    df["residual_threshold"] = threshold
    df["residual_anomaly"] = (df[residual_col] >= threshold).astype(int)

    log(f"Residual anomaly threshold: {threshold}")
    log("Residual anomaly distribution:")
    print(df["residual_anomaly"].value_counts(), flush=True)

    if save_output:
        save_csv(
            df,
            OUTPUT_DIR / "anomaly" / "residual_anomaly_results.csv",
            "Residual anomaly results"
        )

    log("detect_residual_anomalies completed")
    return df, threshold


if __name__ == "__main__":
    try:
        print("RUNNING residual_anomaly_detector.py DIRECTLY", flush=True)

        input_path = OUTPUT_DIR / "anomaly" / "anomaly_ready_data.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                f"{input_path} not found. Run residual_calculator.py first."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded anomaly-ready dataset. Shape: {df.shape}")

        df, threshold = detect_residual_anomalies(
            df=df,
            residual_col="residual_magnitude",
            percentile=99,
            save_output=True
        )

        print("\nSUCCESS: residual_anomaly_detector.py completed", flush=True)
        print("Threshold:", threshold, flush=True)
        print(df[["residual_magnitude", "residual_anomaly"]].head(), flush=True)

    except Exception as e:
        log_error(e)