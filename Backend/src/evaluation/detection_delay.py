import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))


def calculate_detection_delay(df, score_col="final_anomaly_score", threshold=0.7):
    detected = df[df[score_col] >= threshold]

    if detected.empty:
        return None

    return detected["time_index"].iloc[0]


if __name__ == "__main__":
    import pandas as pd
    df = pd.DataFrame({"time_index": [1, 2, 3], "final_anomaly_score": [0.2, 0.8, 0.9]})
    print(calculate_detection_delay(df), flush=True)