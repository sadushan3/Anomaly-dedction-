import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("metrics.py started", flush=True)


def anomaly_ratio(df):
    return df["iforest_anomaly"].mean()


if __name__ == "__main__":
    print("\nRUNNING metrics TEST\n", flush=True)

    import pandas as pd

    df = pd.DataFrame({"iforest_anomaly": [0, 1, 0, 1]})
    print("Anomaly ratio:", anomaly_ratio(df))