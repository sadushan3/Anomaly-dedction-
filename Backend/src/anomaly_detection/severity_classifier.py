import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("severity_classifier.py started", flush=True)

import pandas as pd

from config.config import OUTPUT_DIR
from src.utils import log, log_error, save_csv


def classify_severity(df, save_output=True):
    log("classify_severity started")
    log(f"Input shape: {df.shape}")

    df = df.copy()

    if "final_anomaly_score" not in df.columns:
        raise KeyError("Missing final_anomaly_score column. Run anomaly_fusion.py first.")

    q70 = df["final_anomaly_score"].quantile(0.70)
    q90 = df["final_anomaly_score"].quantile(0.90)

    log(f"Warning threshold: {q70}")
    log(f"Critical threshold: {q90}")

    def label(score):
        if score < q70:
            return "Normal"
        elif score < q90:
            return "Warning"
        else:
            return "Critical"

    df["severity"] = df["final_anomaly_score"].apply(label)

    log("Severity distribution:")
    print(df["severity"].value_counts(), flush=True)

    if save_output:
        save_csv(
            df,
            OUTPUT_DIR / "anomaly" / "severity_results.csv",
            "Severity results"
        )

    log("classify_severity completed")
    return df


if __name__ == "__main__":
    try:
        print("RUNNING severity_classifier.py DIRECTLY", flush=True)

        input_path = OUTPUT_DIR / "anomaly" / "fused_anomaly_results.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                f"{input_path} not found. Run anomaly_fusion.py first."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded fused anomaly results. Shape: {df.shape}")

        df = classify_severity(df, save_output=True)

        print("\nSUCCESS: severity_classifier.py completed", flush=True)
        print(df[["final_anomaly_score", "severity"]].head(), flush=True)

    except Exception as e:
        log_error(e)