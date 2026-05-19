import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import numpy as np
from src.utils import log, log_error


def add_sensor_noise(df, sensor_cols, noise_level=0.01):
    log("add_sensor_noise started")
    df = df.copy()

    for col in sensor_cols:
        noise = np.random.normal(0, noise_level, size=len(df))
        df[f"{col}_noisy"] = df[col] + noise

    log("Noise injection completed")
    return df


if __name__ == "__main__":
    try:
        import pandas as pd
        df = pd.DataFrame({"s1": [1, 1, 1, 1]})
        print(add_sensor_noise(df, ["s1"]), flush=True)
    except Exception as e:
        log_error(e)