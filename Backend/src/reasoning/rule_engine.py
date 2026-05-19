import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("rule_engine.py started", flush=True)

import pandas as pd

from config.config import OUTPUT_DIR, XS_COLS
from src.utils import log, log_error, save_csv
from src.explainability.sensor_residual_ranking import rank_sensor_residuals
from src.reasoning.knowledge_graph import map_sensor_to_component
from src.reasoning.causal_graph import explain_causal_effect
from src.reasoning.sensor_dependency_graph import get_dependencies


def infer_root_cause(top_sensors):
    sensor_names = [sensor for sensor, _ in top_sensors]
    components = [map_sensor_to_component(sensor) for sensor in sensor_names]

    if "fuel_flow" in sensor_names and "combustor_temperature" in sensor_names:
        return "Combustion instability"

    if "combustion_system" in components:
        return "Possible combustion system issue"

    if "compressor_system" in components or "compressor_pressure_system" in components:
        return "Possible compressor pressure or thermal issue"

    if "turbine_system" in components:
        return "Possible turbine thermal issue"

    if "fan_system" in components:
        return "Possible fan system instability"

    if "core_system" in components:
        return "Possible core shaft behavior issue"

    return "General abnormal engine behavior"


def generate_reasoning(row, sensor_cols):
    top_sensors = rank_sensor_residuals(row, sensor_cols, top_n=3)
    root_cause = infer_root_cause(top_sensors)

    top_sensor_names = [sensor for sensor, _ in top_sensors]
    components = [map_sensor_to_component(sensor) for sensor in top_sensor_names]

    causal_notes = [explain_causal_effect(sensor) for sensor in top_sensor_names]

    dependency_notes = []
    for sensor in top_sensor_names:
        deps = get_dependencies(sensor)
        if deps:
            dependency_notes.append(f"{sensor} may influence {', '.join(deps)}")

    reasoning_text = (
        f"Root cause reasoning suggests: {root_cause}. "
        f"Top contributing sensors: {', '.join(top_sensor_names)}. "
        f"Affected components: {', '.join(sorted(set(components)))}. "
        f"Causal evidence: {' '.join(causal_notes)}"
    )

    if dependency_notes:
        reasoning_text += f" Sensor dependency evidence: {'; '.join(dependency_notes)}."

    return root_cause, ", ".join(top_sensor_names), ", ".join(sorted(set(components))), reasoning_text


def apply_reasoning(df, save_output=True):
    log("apply_reasoning started")
    log(f"Input shape: {df.shape}")

    df = df.copy()

    missing_residual_cols = [
        f"residual_{sensor}" for sensor in XS_COLS
        if f"residual_{sensor}" not in df.columns
    ]

    if missing_residual_cols:
        raise KeyError(f"Missing residual columns: {missing_residual_cols}")

    root_causes = []
    reasoning_top_sensors = []
    affected_components = []
    reasoning_texts = []

    for idx, row in df.iterrows():
        root_cause, top_sensors, components, reasoning_text = generate_reasoning(row, XS_COLS)

        root_causes.append(root_cause)
        reasoning_top_sensors.append(top_sensors)
        affected_components.append(components)
        reasoning_texts.append(reasoning_text)

        if idx % 50000 == 0:
            log(f"Reasoned rows: {idx}/{len(df)}")

    df["root_cause"] = root_causes
    df["reasoning_top_sensors"] = reasoning_top_sensors
    df["affected_components"] = affected_components
    df["reasoning_explanation"] = reasoning_texts

    log("Root cause distribution:")
    print(df["root_cause"].value_counts(), flush=True)

    if save_output:
        save_csv(
            df,
            OUTPUT_DIR / "reasoning" / "reasoning_results.csv",
            "Reasoning results"
        )

    log("apply_reasoning completed")
    return df


if __name__ == "__main__":
    try:
        print("RUNNING rule_engine.py WITH REAL DATA", flush=True)

        input_path = OUTPUT_DIR / "uncertainty" / "confidence_results.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                f"{input_path} not found. Run confidence_estimator.py first."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded confidence results. Shape: {df.shape}")

        df = apply_reasoning(df, save_output=True)

        print("\nSUCCESS: rule_engine.py completed", flush=True)
        print(
            df[
                [
                    "severity",
                    "root_cause",
                    "reasoning_top_sensors",
                    "affected_components",
                    "reasoning_explanation"
                ]
            ].head(),
            flush=True
        )

    except Exception as e:
        log_error(e)