import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.utils import log, log_error


def simulate_degradation(df, sensor_col, degradation_rate=0.001):
    log("simulate_degradation started")
    df = df.copy()

    df[f"{sensor_col}_degraded"] = df[sensor_col] * (
        1 + degradation_rate * df["time_index"]
    )

    log("Degradation simulation completed")
    return df


if __name__ == "__main__":
    try:
        import pandas as pd
        df = pd.DataFrame({"time_index": range(5), "temp": [10, 10, 10, 10, 10]})
        print(simulate_degradation(df, "temp"), flush=True)
    except Exception as e:
        log_error(e)