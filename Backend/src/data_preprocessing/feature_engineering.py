import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("feature_engineering.py started", flush=True)

from config.config import PROCESSED_DIR
from src.utils import log, log_error, save_csv


def add_rolling_features(df, sensor_cols, window=10):
    log("add_rolling_features started")
    log(f"Input shape: {df.shape}")
    log(f"Rolling window: {window}")

    df = df.copy()

    for col in sensor_cols:
        log(f"Creating rolling features for: {col}")

        df[f"{col}_roll_mean"] = (
            df[col].rolling(window, min_periods=1).mean()
        )

        df[f"{col}_roll_std"] = (
            df[col].rolling(window, min_periods=1).std().fillna(0)
        )

    log(f"Rolling features added. Shape: {df.shape}")
    return df


def add_delta_features(df, sensor_cols):
    log("add_delta_features started")
    log(f"Input shape: {df.shape}")

    df = df.copy()

    for col in sensor_cols:
        log(f"Creating delta feature for: {col}")
        df[f"{col}_delta"] = df[col].diff().fillna(0)

    log(f"Delta features added. Shape: {df.shape}")
    return df


def create_feature_engineered_data(df, sensor_cols, window=10, save_output=True):
    log("create_feature_engineered_data started")

    df = add_rolling_features(df, sensor_cols, window=window)
    df = add_delta_features(df, sensor_cols)

    if save_output:
        output_path = PROCESSED_DIR / "feature_engineered_data.csv"
        save_csv(df, output_path, "Feature engineered data")

    log("create_feature_engineered_data completed")
    return df


if __name__ == "__main__":
    try:
        from config.config import XS_COLS
        from src.data_preprocessing.data_loader import load_dataset
        from src.data_preprocessing.cleaner import clean_data

        print("RUNNING feature_engineering.py DIRECTLY", flush=True)

        df = load_dataset(save_output=True)
        df = clean_data(df)

        df_fe = create_feature_engineered_data(
            df=df,
            sensor_cols=XS_COLS,
            window=10,
            save_output=True
        )

        print("\nSUCCESS: feature_engineering.py completed", flush=True)
        print("Feature engineered shape:", df_fe.shape, flush=True)
        print(df_fe.head(), flush=True)

    except Exception as e:
        log_error(e)