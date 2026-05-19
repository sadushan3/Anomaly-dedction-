import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("cleaner.py started", flush=True)

from config.config import PROCESSED_DIR
from src.utils import log, log_error, save_csv


def clean_data(df, save_output=False):
    log("clean_data started")
    log(f"Input shape: {df.shape}")

    df = df.copy()

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates()
    log(f"Duplicates removed: {before - len(df)}")

    # Select numeric columns
    numeric_cols = df.select_dtypes(include=["number"]).columns
    log(f"Numeric columns: {len(numeric_cols)}")

    # Missing values handling
    missing_before = df.isnull().sum().sum()
    log(f"Missing before: {missing_before}")

    df[numeric_cols] = df[numeric_cols].ffill().bfill()

    missing_after = df.isnull().sum().sum()
    log(f"Missing after: {missing_after}")

    # Remove constant columns
    constant_cols = [col for col in numeric_cols if df[col].nunique() == 1]
    log(f"Constant columns: {constant_cols}")

    df = df.drop(columns=constant_cols)

    log(f"Cleaning completed. Output shape: {df.shape}")

    # 🔥 Save cleaned data
    if save_output:
        output_path = PROCESSED_DIR / "preprocessed_cleaned_data.csv"
        save_csv(df, output_path, "Preprocessed cleaned data")

    return df


if __name__ == "__main__":
    try:
        from src.data_preprocessing.data_loader import load_dataset

        print("RUNNING cleaner.py DIRECTLY", flush=True)

        df = load_dataset(save_output=True)

        df_clean = clean_data(df, save_output=True)

        print("\nSUCCESS: cleaner.py completed", flush=True)
        print("Cleaned shape:", df_clean.shape, flush=True)
        print(df_clean.head(), flush=True)

    except Exception as e:
        log_error(e)