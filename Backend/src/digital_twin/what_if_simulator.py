import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.utils import log, log_error


def run_what_if(df, sensor_col, change_percent=10):
    log("run_what_if started")
    df = df.copy()

    df[f"what_if_{sensor_col}"] = df[sensor_col] * (1 + change_percent / 100)

    log("What-if simulation completed")
    return df


if __name__ == "__main__":
    try:
        import pandas as pd
        df = pd.DataFrame({"fuel_flow": [100, 110, 120]})
        print(run_what_if(df, "fuel_flow", 10), flush=True)
    except Exception as e:
        log_error(e)