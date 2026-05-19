import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("root_cause_tracker.py started", flush=True)

import pandas as pd

from config.config import OUTPUT_DIR
from src.utils import log, log_error, save_csv


def track_root_causes(df, save_output=True):
    log("track_root_causes started")

    if "root_cause" not in df.columns:
        raise KeyError("Missing root_cause column. Run rule_engine.py first.")

    counts = df["root_cause"].value_counts().reset_index()
    counts.columns = ["root_cause", "count"]

    log("Root cause summary:")
    print(counts, flush=True)

    if save_output:
        save_csv(
            counts,
            OUTPUT_DIR / "reasoning" / "root_cause_summary.csv",
            "Root cause summary"
        )

    return counts


if __name__ == "__main__":
    try:
        input_path = OUTPUT_DIR / "reasoning" / "temporal_reasoning_results.csv"

        if not input_path.exists():
            input_path = OUTPUT_DIR / "reasoning" / "reasoning_results.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                "Reasoning results not found. Run rule_engine.py first."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded reasoning data. Shape: {df.shape}")

        summary = track_root_causes(df, save_output=True)

        print("\nSUCCESS: root_cause_tracker.py completed", flush=True)

    except Exception as e:
        log_error(e)