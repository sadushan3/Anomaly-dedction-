import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("sensor_residual_ranking.py started", flush=True)


def rank_sensor_residuals(row, sensor_cols, top_n=3):
    residuals = {}

    for sensor in sensor_cols:
        residual_col = f"residual_{sensor}"
        residuals[sensor] = abs(row[residual_col])

    ranked = sorted(residuals.items(), key=lambda x: x[1], reverse=True)

    return ranked[:top_n]


if __name__ == "__main__":
    print("\nRUNNING sensor_residual_ranking TEST\n", flush=True)

    import pandas as pd

    dummy = pd.DataFrame({
        "residual_a": [1],
        "residual_b": [5],
        "residual_c": [2]
    })

    row = dummy.iloc[0]
    sensors = ["a", "b", "c"]

    print(rank_sensor_residuals(row, sensors))