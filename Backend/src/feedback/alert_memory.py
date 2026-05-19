import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import pandas as pd
from pathlib import Path

from config.config import OUTPUT_DIR
from src.utils import log, log_error


def save_alert_memory(df, save_output=True):
    log("save_alert_memory started")

    file = OUTPUT_DIR / "feedback" / "alert_memory.csv"
    file.parent.mkdir(parents=True, exist_ok=True)

    # Select important columns from real pipeline
    required_cols = [
        "time_index",
        "severity",
        "final_anomaly_score",
        "confidence_score",
        "root_cause",
        "reasoning_explanation"
    ]

    existing_cols = [col for col in required_cols if col in df.columns]
    df_memory = df[existing_cols].copy()

    if file.exists():
        old = pd.read_csv(file)
        combined = pd.concat([old, df_memory], ignore_index=True)
    else:
        combined = df_memory

    combined.to_csv(file, index=False)

    log(f"Alert memory saved to: {file}")
    return file


if __name__ == "__main__":
    try:
        input_path = OUTPUT_DIR / "reasoning" / "temporal_reasoning_results.csv"

        if not input_path.exists():
            raise FileNotFoundError("Run reasoning modules first.")

        df = pd.read_csv(input_path)

        save_alert_memory(df)

        print("SUCCESS: alert_memory.py completed", flush=True)

    except Exception as e:
        log_error(e)