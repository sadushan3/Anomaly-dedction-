import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("temporal_reasoning.py started", flush=True)

import pandas as pd

from config.config import OUTPUT_DIR
from src.utils import log, log_error, save_csv


def detect_anomaly_progression(df, score_col="final_anomaly_score", save_output=True):
    log("detect_anomaly_progression started")
    log(f"Input shape: {df.shape}")

    df = df.copy()

    if score_col not in df.columns:
        raise KeyError(f"Missing score column: {score_col}")

    df["score_change"] = df[score_col].diff().fillna(0)
    df["score_rolling_mean_10"] = df[score_col].rolling(10, min_periods=1).mean()

    def trend_label(change):
        if change > 0.02:
            return "Worsening"
        elif change < -0.02:
            return "Improving"
        else:
            return "Stable"

    df["anomaly_trend"] = df["score_change"].apply(trend_label)

    log("Anomaly trend distribution:")
    print(df["anomaly_trend"].value_counts(), flush=True)

    if save_output:
        save_csv(
            df,
            OUTPUT_DIR / "reasoning" / "temporal_reasoning_results.csv",
            "Temporal reasoning results"
        )

    log("detect_anomaly_progression completed")
    return df


if __name__ == "__main__":
    try:
        input_path = OUTPUT_DIR / "reasoning" / "reasoning_results.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                f"{input_path} not found. Run rule_engine.py first."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded reasoning results. Shape: {df.shape}")

        df = detect_anomaly_progression(df, save_output=True)

        print("\nSUCCESS: temporal_reasoning.py completed", flush=True)
        print(df[["final_anomaly_score", "score_change", "anomaly_trend"]].head(), flush=True)

    except Exception as e:
        log_error(e)