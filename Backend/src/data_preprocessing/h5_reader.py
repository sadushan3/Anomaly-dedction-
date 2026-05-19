import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("h5_reader.py started", flush=True)

import h5py
import pandas as pd

from Backend.config.config import W_COLS, XS_COLS
from src.utils import log, log_error


def read_single_h5_file(file_path, dataset_id, split="dev", max_rows=None):
    log("read_single_h5_file started")
    log(f"File path: {file_path}")

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    with h5py.File(file_path, "r") as f:
        keys = list(f.keys())
        log(f"H5 keys: {keys}")

        w_key = f"W_{split}"
        xs_key = f"X_s_{split}"

        if w_key not in f:
            raise KeyError(f"Missing key: {w_key}")
        if xs_key not in f:
            raise KeyError(f"Missing key: {xs_key}")

        W = f[w_key][:]
        Xs = f[xs_key][:]

        log(f"W shape before limit: {W.shape}")
        log(f"X_s shape before limit: {Xs.shape}")

    if max_rows:
        W = W[:max_rows]
        Xs = Xs[:max_rows]
        log(f"W shape after limit: {W.shape}")
        log(f"X_s shape after limit: {Xs.shape}")

    if W.shape[1] != len(W_COLS):
        raise ValueError(f"W column mismatch. Dataset has {W.shape[1]}, config has {len(W_COLS)}")

    if Xs.shape[1] != len(XS_COLS):
        raise ValueError(f"X_s column mismatch. Dataset has {Xs.shape[1]}, config has {len(XS_COLS)}")

    df_w = pd.DataFrame(W, columns=W_COLS)
    df_xs = pd.DataFrame(Xs, columns=XS_COLS)

    df = pd.concat([df_w, df_xs], axis=1)
    df["time_index"] = range(len(df))
    df["dataset_id"] = dataset_id

    log(f"Data loaded successfully. Shape: {df.shape}")
    print(df.head(), flush=True)

    return df


if __name__ == "__main__":
    try:
        from Backend.config.config import RAW_DATA_DIR, DATASET_FILE, DATASET_ID, MAX_ROWS

        print("RUNNING h5_reader.py DIRECTLY", flush=True)

        df = read_single_h5_file(
            RAW_DATA_DIR / DATASET_FILE,
            DATASET_ID,
            split="dev",
            max_rows=MAX_ROWS
        )

        print("SUCCESS: h5_reader.py completed", flush=True)
        print("Final shape:", df.shape, flush=True)

    except Exception as e:
        log_error(e)