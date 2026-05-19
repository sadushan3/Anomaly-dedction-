import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("data_loader.py started", flush=True)

from config.config import RAW_DATA_DIR, DATASET_FILE, DATASET_ID, MAX_ROWS, INTERIM_DIR
from src.data_preprocessing.h5_reader import read_single_h5_file
from src.utils import log, log_error, save_csv


def load_dataset(max_rows=MAX_ROWS, save_output=True):
    log("load_dataset started")

    file_path = RAW_DATA_DIR / DATASET_FILE
    log(f"Loading dataset from: {file_path}")
    log(f"Max rows used: {max_rows}")

    df = read_single_h5_file(
        file_path=file_path,
        dataset_id=DATASET_ID,
        split="dev",
        max_rows=max_rows
    )

    log(f"Dataset loaded successfully. Shape: {df.shape}")

    if save_output:
        output_path = INTERIM_DIR / "raw_loaded_DS01_005.csv"
        save_csv(df, output_path, "Raw loaded dataset")

    return df


if __name__ == "__main__":
    try:
        df = load_dataset(save_output=True)

        print("\nSUCCESS: data_loader.py completed", flush=True)
        print("Loaded shape:", df.shape, flush=True)
        print(df.head(), flush=True)

    except Exception as e:
        log_error(e)