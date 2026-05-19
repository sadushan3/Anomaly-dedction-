import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("dataset_merger.py started", flush=True)

from config.config import INTERIM_DIR
from src.data_preprocessing.data_loader import load_dataset
from src.utils import log, log_error


def prepare_single_dataset():
    log("prepare_single_dataset started")

    df = load_dataset()

    output_path = INTERIM_DIR / "merged_DS01_005.csv"
    df.to_csv(output_path, index=False)

    log(f"Single dataset prepared and saved to: {output_path}")
    return df


if __name__ == "__main__":
    try:
        df = prepare_single_dataset()
        print(df.head(), flush=True)
        print("SUCCESS: dataset_merger.py completed", flush=True)
    except Exception as e:
        log_error(e)