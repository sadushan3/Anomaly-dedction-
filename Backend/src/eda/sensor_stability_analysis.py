import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.utils import log, log_error


def analyze_sensor_stability(df, sensor_cols):
    log("analyze_sensor_stability started")

    stability = {}

    for col in sensor_cols:
        stability[col] = {
            "variance": df[col].var(),
            "std": df[col].std()
        }

    log("Sensor stability analysis completed")
    return stability


if __name__ == "__main__":
    try:
        import pandas as pd
        df = pd.DataFrame({"s1": [1, 1, 1], "s2": [1, 5, 9]})
        print(analyze_sensor_stability(df, ["s1", "s2"]), flush=True)
    except Exception as e:
        log_error(e)