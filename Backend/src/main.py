import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))

print("main.py started", flush=True)

import pandas as pd

from config.config import OUTPUT_DIR
from src.utils import log, log_error, save_csv

from src.uncertainty.model_agreement import add_model_agreement
from src.uncertainty.confidence_estimator import add_confidence_scores

from src.reasoning.rule_engine import apply_reasoning
from src.reasoning.temporal_reasoning import detect_anomaly_progression
from src.reasoning.root_cause_tracker import track_root_causes

from src.feedback.alert_memory import save_alert_memory


def run_final_system_pipeline():
    """
    Final Health Monitoring Pipeline.

    IMPORTANT:
    This file does NOT train models.
    It uses the output created by the anomaly detection pipeline.

    Required input:
        outputs/anomaly/early_warning_results.csv

    It adds:
        - model agreement
        - confidence score
        - uncertainty score
        - root cause reasoning
        - temporal trend
        - alert memory
        - final dashboard-ready output
    """

    try:
        log("=" * 80)
        log("FINAL HEALTH MONITORING PIPELINE STARTED")
        log("Mode: Post-anomaly intelligence layer")
        log("No model retraining will be performed")

        input_path = OUTPUT_DIR / "anomaly" / "early_warning_results.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                f"{input_path} not found. "
                "Run the anomaly pipeline first until early_warning_score.py."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded early warning results. Shape: {df.shape}")

        # 1. Model agreement
        log("Step 1/6: Model agreement")
        df = add_model_agreement(df, save_output=False)

        # 2. Confidence and uncertainty
        log("Step 2/6: Confidence and uncertainty")
        df = add_confidence_scores(df, save_output=False)

        # 3. Root cause reasoning
        log("Step 3/6: Root cause reasoning")
        df = apply_reasoning(df, save_output=False)

        # 4. Temporal reasoning
        log("Step 4/6: Temporal trend reasoning")
        df = detect_anomaly_progression(df, save_output=False)

        # 5. Alert memory
        log("Step 5/6: Saving alert memory")
        save_alert_memory(df)

        # 6. Root cause summary
        log("Step 6/6: Root cause tracking")
        root_cause_summary = track_root_causes(df, save_output=True)

        # Save final dashboard-ready dataset
        final_path = OUTPUT_DIR / "final" / "final_health_monitoring_results.csv"

        save_csv(
            df,
            final_path,
            "Final health monitoring results"
        )

        latest = df.iloc[-1]

        final_summary = {
            "latest_time_index": latest.get("time_index", "N/A"),
            "latest_severity": latest.get("severity", "Unknown"),
            "latest_final_anomaly_score": round(float(latest.get("final_anomaly_score", 0)), 4),
            "latest_early_warning_flag": int(latest.get("early_warning_flag", 0)),
            "latest_confidence_score": round(float(latest.get("confidence_score", 0)), 4),
            "latest_uncertainty_score": round(float(latest.get("uncertainty_score", 0)), 4),
            "latest_model_agreement": latest.get("model_agreement_label", "Unknown"),
            "latest_root_cause": latest.get("root_cause", "Unknown"),
            "latest_trend": latest.get("anomaly_trend", "Unknown"),
            "total_records": int(len(df)),
            "normal_count": int((df["severity"] == "Normal").sum()) if "severity" in df.columns else 0,
            "warning_count": int((df["severity"] == "Warning").sum()) if "severity" in df.columns else 0,
            "critical_count": int((df["severity"] == "Critical").sum()) if "severity" in df.columns else 0,
            "early_warning_count": int(df["early_warning_flag"].sum()) if "early_warning_flag" in df.columns else 0,
        }

        log("=" * 80)
        log("FINAL HEALTH MONITORING PIPELINE COMPLETED SUCCESSFULLY")

        print("\nFINAL SYSTEM SUMMARY", flush=True)
        for key, value in final_summary.items():
            print(f"{key}: {value}", flush=True)

        print("\nOUTPUT FILES", flush=True)
        print(f"Final dashboard dataset: {final_path}", flush=True)
        print(f"Root cause summary: {OUTPUT_DIR / 'reasoning' / 'root_cause_summary.csv'}", flush=True)
        print(f"Alert memory: {OUTPUT_DIR / 'feedback' / 'alert_memory.csv'}", flush=True)

        return df, final_summary, root_cause_summary

    except Exception as e:
        log_error(e)
        raise e


if __name__ == "__main__":
    run_final_system_pipeline()