import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("early_warning_score.py started", flush=True)

import pandas as pd

from config.config import OUTPUT_DIR
from src.utils import log, log_error, save_csv


def calculate_early_warning_score(
    df,
    score_col="final_anomaly_score",
    window=10,
    save_output=True
):
    log("calculate_early_warning_score started")
    log(f"Input shape: {df.shape}")
    log(f"Score column: {score_col}")
    log(f"Window: {window}")

    df = df.copy()

    if score_col not in df.columns:
        raise KeyError(f"Missing score column: {score_col}")

    df["early_warning_score"] = (
        df[score_col].rolling(window, min_periods=1).mean()
    )

    threshold = df["early_warning_score"].quantile(0.90)
    df["early_warning_threshold"] = threshold
    df["early_warning_flag"] = (df["early_warning_score"] >= threshold).astype(int)

    log(f"Early warning threshold: {threshold}")
    log("Early warning distribution:")
    print(df["early_warning_flag"].value_counts(), flush=True)

    if save_output:
        save_csv(
            df,
            OUTPUT_DIR / "anomaly" / "early_warning_results.csv",
            "Early warning results"
        )

    log("calculate_early_warning_score completed")
    return df


if __name__ == "__main__":
    try:
        print("RUNNING early_warning_score.py DIRECTLY", flush=True)

        input_path = OUTPUT_DIR / "anomaly" / "severity_results.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                f"{input_path} not found. Run severity_classifier.py first."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded severity results. Shape: {df.shape}")

        df = calculate_early_warning_score(
            df=df,
            score_col="final_anomaly_score",
            window=10,
            save_output=True
        )

        print("\nSUCCESS: early_warning_score.py completed", flush=True)
        print(
            df[
                [
                    "final_anomaly_score",
                    "early_warning_score",
                    "early_warning_flag"
                ]
            ].head(),
            flush=True
        )

    except Exception as e:
        log_error(e)