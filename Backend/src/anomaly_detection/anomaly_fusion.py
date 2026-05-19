import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("anomaly_fusion.py started", flush=True)

import pandas as pd

from config.config import OUTPUT_DIR
from src.utils import log, log_error, save_csv


def normalize(series):
    return (series - series.min()) / (series.max() - series.min() + 1e-8)


def fuse_anomaly_scores(df, save_output=True):
    log("fuse_anomaly_scores started")
    log(f"Input shape: {df.shape}")

    df = df.copy()

    if "residual_magnitude" not in df.columns:
        raise KeyError("Missing residual_magnitude column")

    df["residual_score_norm"] = normalize(df["residual_magnitude"])

    if "iforest_score" in df.columns:
        df["iforest_score_norm"] = normalize(df["iforest_score"])
    else:
        df["iforest_score_norm"] = 0.0

    if "lstm_ae_error" in df.columns:
        df["lstm_ae_score_norm"] = normalize(df["lstm_ae_error"])
    else:
        df["lstm_ae_score_norm"] = 0.0

    df["final_anomaly_score"] = (
        0.4 * df["residual_score_norm"] +
        0.4 * df["iforest_score_norm"] +
        0.2 * df["lstm_ae_score_norm"]
    )

    log("Final anomaly score summary:")
    print(df["final_anomaly_score"].describe(), flush=True)

    if save_output:
        save_csv(
            df,
            OUTPUT_DIR / "anomaly" / "fused_anomaly_results.csv",
            "Fused anomaly results"
        )

    log("fuse_anomaly_scores completed")
    return df


if __name__ == "__main__":
    try:
        print("RUNNING anomaly_fusion.py DIRECTLY", flush=True)

        input_path = OUTPUT_DIR / "anomaly" / "lstm_autoencoder_results.csv"

        if not input_path.exists():
            input_path = OUTPUT_DIR / "anomaly" / "isolation_forest_results.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                "No anomaly result found. Run isolation_forest.py first, then optionally lstm_autoencoder.py."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded anomaly results. Shape: {df.shape}")

        df = fuse_anomaly_scores(df, save_output=True)

        print("\nSUCCESS: anomaly_fusion.py completed", flush=True)
        print(
            df[
                [
                    "residual_score_norm",
                    "iforest_score_norm",
                    "lstm_ae_score_norm",
                    "final_anomaly_score"
                ]
            ].head(),
            flush=True
        )

    except Exception as e:
        log_error(e)