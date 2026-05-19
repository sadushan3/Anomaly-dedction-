import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import matplotlib.pyplot as plt
from src.utils import log, log_error


def plot_sensor_trend(df, sensor_col):
    log(f"plot_sensor_trend started for {sensor_col}")

    plt.figure(figsize=(12, 5))
    plt.plot(df["time_index"], df[sensor_col])
    plt.xlabel("Time Index")
    plt.ylabel(sensor_col)
    plt.title(f"{sensor_col} Trend Over Time")
    plt.tight_layout()
    plt.show()

    log("Trend plot completed")


if __name__ == "__main__":
    try:
        import pandas as pd
        df = pd.DataFrame({"time_index": range(10), "sensor": range(10)})
        plot_sensor_trend(df, "sensor")
    except Exception as e:
        log_error(e)