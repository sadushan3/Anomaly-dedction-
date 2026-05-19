import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("model_agreement.py started", flush=True)

import pandas as pd

from config.config import OUTPUT_DIR
from src.utils import log, log_error, save_csv


def calculate_model_agreement(row):
    """
    Checks how many anomaly detectors agree.

    Uses:
    - residual_anomaly
    - iforest_anomaly
    - lstm_ae_anomaly
    """

    residual_flag = int(row.get("residual_anomaly", 0))
    iforest_flag = int(row.get("iforest_anomaly", 0))
    lstm_ae_flag = int(row.get("lstm_ae_anomaly", 0))

    flags = [residual_flag, iforest_flag, lstm_ae_flag]

    anomaly_votes = sum(flags)
    normal_votes = len(flags) - anomaly_votes

    agreement_count = max(anomaly_votes, normal_votes)
    agreement_score = agreement_count / len(flags)

    if anomaly_votes >= 2:
        agreement_label = "Anomaly Agreement"
    elif normal_votes >= 2:
        agreement_label = "Normal Agreement"
    else:
        agreement_label = "Uncertain"

    return agreement_score, agreement_label, anomaly_votes


def add_model_agreement(df, save_output=True):
    log("add_model_agreement started")
    log(f"Input shape: {df.shape}")

    df = df.copy()

    required_cols = ["residual_anomaly", "iforest_anomaly", "lstm_ae_anomaly"]
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise KeyError(f"Missing required anomaly columns: {missing_cols}")

    agreement_scores = []
    agreement_labels = []
    anomaly_votes_list = []

    for idx, row in df.iterrows():
        score, label, votes = calculate_model_agreement(row)

        agreement_scores.append(score)
        agreement_labels.append(label)
        anomaly_votes_list.append(votes)

        if idx % 50000 == 0:
            log(f"Processed agreement rows: {idx}/{len(df)}")

    df["model_agreement_score"] = agreement_scores
    df["model_agreement_label"] = agreement_labels
    df["anomaly_model_votes"] = anomaly_votes_list

    log("Model agreement distribution:")
    print(df["model_agreement_label"].value_counts(), flush=True)

    if save_output:
        save_csv(
            df,
            OUTPUT_DIR / "uncertainty" / "model_agreement_results.csv",
            "Model agreement results"
        )

    log("add_model_agreement completed")
    return df


if __name__ == "__main__":
    try:
        print("RUNNING model_agreement.py DIRECTLY", flush=True)

        input_path = OUTPUT_DIR / "anomaly" / "early_warning_results.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                f"{input_path} not found. Run early_warning_score.py first."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded early warning results. Shape: {df.shape}")

        df = add_model_agreement(df, save_output=True)

        print("\nSUCCESS: model_agreement.py completed", flush=True)
        print(
            df[
                [
                    "residual_anomaly",
                    "iforest_anomaly",
                    "lstm_ae_anomaly",
                    "model_agreement_score",
                    "model_agreement_label",
                    "anomaly_model_votes"
                ]
            ].head(),
            flush=True
        )

    except Exception as e:
        log_error(e)