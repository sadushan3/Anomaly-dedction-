import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("confidence_estimator.py started", flush=True)

import pandas as pd

from config.config import OUTPUT_DIR
from src.utils import log, log_error, save_csv


def estimate_confidence(row):
    """
    Confidence is calculated using:
    - model agreement score
    - final anomaly score strength
    """

    agreement_score = float(row.get("model_agreement_score", 0.5))
    final_score = float(row.get("final_anomaly_score", 0))

    # Normalize final score effect
    if final_score >= 0.7:
        score_strength = 1.0
    elif final_score >= 0.4:
        score_strength = 0.8
    elif final_score >= 0.2:
        score_strength = 0.6
    else:
        score_strength = 0.4

    confidence = (0.7 * agreement_score) + (0.3 * score_strength)

    return round(min(max(confidence, 0), 1), 3)


def classify_confidence_level(confidence):
    if confidence >= 0.85:
        return "High"
    elif confidence >= 0.65:
        return "Medium"
    else:
        return "Low"


def add_confidence_scores(df, save_output=True):
    log("add_confidence_scores started")
    log(f"Input shape: {df.shape}")

    df = df.copy()

    if "model_agreement_score" not in df.columns:
        raise KeyError(
            "Missing model_agreement_score. Run model_agreement.py first."
        )

    if "final_anomaly_score" not in df.columns:
        raise KeyError(
            "Missing final_anomaly_score. Run anomaly_fusion.py first."
        )

    df["confidence_score"] = df.apply(estimate_confidence, axis=1)
    df["confidence_level"] = df["confidence_score"].apply(classify_confidence_level)

    # Uncertainty is inverse of confidence
    df["uncertainty_score"] = 1 - df["confidence_score"]

    log("Confidence level distribution:")
    print(df["confidence_level"].value_counts(), flush=True)

    log("Confidence score summary:")
    print(df["confidence_score"].describe(), flush=True)

    if save_output:
        save_csv(
            df,
            OUTPUT_DIR / "uncertainty" / "confidence_results.csv",
            "Confidence results"
        )

    log("add_confidence_scores completed")
    return df


if __name__ == "__main__":
    try:
        print("RUNNING confidence_estimator.py DIRECTLY", flush=True)

        input_path = OUTPUT_DIR / "uncertainty" / "model_agreement_results.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                f"{input_path} not found. Run model_agreement.py first."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded model agreement results. Shape: {df.shape}")

        df = add_confidence_scores(df, save_output=True)

        print("\nSUCCESS: confidence_estimator.py completed", flush=True)
        print(
            df[
                [
                    "final_anomaly_score",
                    "model_agreement_score",
                    "confidence_score",
                    "confidence_level",
                    "uncertainty_score"
                ]
            ].head(),
            flush=True
        )

    except Exception as e:
        log_error(e)