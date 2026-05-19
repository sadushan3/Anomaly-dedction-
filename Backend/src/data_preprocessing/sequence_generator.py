import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import numpy as np
from src.utils import log, log_error


def create_sequences(df, feature_cols, window_size=50):
    log("create_sequences started")
    values = df[feature_cols].values
    sequences = []

    for i in range(len(values) - window_size):
        sequences.append(values[i:i + window_size])

    sequences = np.array(sequences, dtype=np.float32)
    log(f"Sequences created. Shape: {sequences.shape}")
    return sequences


if __name__ == "__main__":
    try:
        import pandas as pd
        df = pd.DataFrame({"a": range(100), "b": range(100)})
        seq = create_sequences(df, ["a", "b"], window_size=10)
        print(seq.shape, flush=True)
    except Exception as e:
        log_error(e)