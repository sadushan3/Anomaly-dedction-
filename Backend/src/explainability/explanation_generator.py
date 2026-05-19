import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("explanation_generator.py started", flush=True)

import pandas as pd

from config.config import OUTPUT_DIR, XS_COLS
from src.utils import log, log_error, save_csv
from src.explainability.sensor_residual_ranking import rank_sensor_residuals
from src.explainability.sensor_grouping import get_sensor_group
from src.explainability.subsystem_explainer import explain_subsystem
from src.explainability.counterfactuals import generate_counterfactual


def calculate_health_index(final_anomaly_score):
    """
    Converts anomaly score into health percentage.
    High anomaly score = low health.
    """
    health = 100 - (final_anomaly_score * 100)
    health = max(0, min(100, health))
    return health


def generate_explanation(row, sensor_cols):
    top_sensors = rank_sensor_residuals(row, sensor_cols, top_n=3)

    sensor_names = [sensor for sensor, _ in top_sensors]
    sensor_text = ", ".join(sensor_names)

    groups = [get_sensor_group(sensor) for sensor in sensor_names]
    group_text = ", ".join(sorted(set(groups)))

    severity = row.get("severity", "Unknown")
    final_score = row.get("final_anomaly_score", 0)
    residual = row.get("residual_magnitude", 0)
    early_flag = row.get("early_warning_flag", 0)

    health_index = calculate_health_index(final_score)

    warning_text = (
        "Early warning is active, indicating a sustained abnormal trend."
        if early_flag == 1
        else "No sustained early warning trend detected."
    )

    explanation = (
        f"{severity} anomaly detected. "
        f"Top contributing sensors are {sensor_text}. "
        f"Affected subsystem group(s): {group_text}. "
        f"Digital Twin residual magnitude is {residual:.4f}. "
        f"Final anomaly score is {final_score:.4f}. "
        f"Estimated health index is {health_index:.2f}%. "
        f"{warning_text}"
    )

    return explanation


def generate_counterfactual_summary(row, top_sensors):
    messages = []

    for sensor, _ in top_sensors:
        expected_col = f"expected_{sensor}"

        if sensor in row.index and expected_col in row.index:
            messages.append(generate_counterfactual(row, sensor))

    if not messages:
        return "Counterfactual comparison not available."

    return " ".join(messages)


def generate_real_explanations(df, sensor_cols):
    log("generate_real_explanations started")
    log(f"Input shape: {df.shape}")

    df = df.copy()

    explanation_list = []
    top_sensor_list = []
    subsystem_list = []
    counterfactual_list = []
    health_index_list = []

    for idx, row in df.iterrows():
        top_sensors = rank_sensor_residuals(row, sensor_cols, top_n=3)

        top_sensor_names = [sensor for sensor, _ in top_sensors]
        top_sensor_text = ", ".join(top_sensor_names)

        subsystem_text = explain_subsystem(top_sensors)
        explanation = generate_explanation(row, sensor_cols)
        counterfactual = generate_counterfactual_summary(row, top_sensors)

        health_index = calculate_health_index(row.get("final_anomaly_score", 0))

        explanation_list.append(explanation)
        top_sensor_list.append(top_sensor_text)
        subsystem_list.append(subsystem_text)
        counterfactual_list.append(counterfactual)
        health_index_list.append(health_index)

        if idx % 50000 == 0:
            log(f"Generated explanations: {idx}/{len(df)}")

    df["health_index"] = health_index_list
    df["top_sensors"] = top_sensor_list
    df["affected_subsystems"] = subsystem_list
    df["counterfactual_explanation"] = counterfactual_list
    df["human_readable_explanation"] = explanation_list

    log("generate_real_explanations completed")
    return df


if __name__ == "__main__":
    try:
        print("RUNNING explanation_generator.py WITH REAL DATASET", flush=True)

        input_path = OUTPUT_DIR / "anomaly" / "early_warning_results.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                f"{input_path} not found. Run early_warning_score.py first."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded early warning results. Shape: {df.shape}")

        missing_residual_cols = [
            f"residual_{sensor}" for sensor in XS_COLS
            if f"residual_{sensor}" not in df.columns
        ]

        if missing_residual_cols:
            raise KeyError(
                f"Missing residual columns required for explanation: {missing_residual_cols}"
            )

        df_explained = generate_real_explanations(df, XS_COLS)

        save_csv(
            df_explained,
            OUTPUT_DIR / "explanations" / "explanation_results.csv",
            "Explanation results"
        )

        print("\nSUCCESS: explanation_generator.py completed", flush=True)

        print(
            df_explained[
                [
                    "severity",
                    "top_sensors",
                    "affected_subsystems",
                    "health_index",
                    "human_readable_explanation"
                ]
            ].head(),
            flush=True
        )

    except Exception as e:
        log_error(e)