import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("scaler.py started", flush=True)

import joblib
from sklearn.preprocessing import RobustScaler

from config.config import MODEL_DIR, PROCESSED_DIR
from src.utils import log, log_error, save_csv


def scale_features(df, feature_cols, save_output=True):
    log("scale_features started")
    log(f"Input shape: {df.shape}")
    log(f"Feature count: {len(feature_cols)}")

    df = df.copy()

    missing_cols = [col for col in feature_cols if col not in df.columns]

    if missing_cols:
        raise KeyError(f"Missing feature columns: {missing_cols}")

    scaler = RobustScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    scaler_path = MODEL_DIR / "scaler.pkl"
    joblib.dump(scaler, scaler_path)

    log(f"Scaling completed. Scaler saved to: {scaler_path}")

    if save_output:
        output_path = PROCESSED_DIR / "scaled_data.csv"
        save_csv(df, output_path, "Scaled data")

    return df, scaler


if __name__ == "__main__":
    try:
        from config.config import W_COLS, XS_COLS
        from src.data_preprocessing.data_loader import load_dataset
        from src.data_preprocessing.cleaner import clean_data
        from src.data_preprocessing.feature_engineering import create_feature_engineered_data

        print("RUNNING scaler.py DIRECTLY", flush=True)

        df = load_dataset(save_output=True)

        df_clean = clean_data(df)

        save_csv(
            df_clean,
            PROCESSED_DIR / "preprocessed_cleaned_data.csv",
            "Preprocessed cleaned data"
        )

        df_fe = create_feature_engineered_data(
            df=df_clean,
            sensor_cols=XS_COLS,
            window=10,
            save_output=True
        )

        df_scaled, scaler = scale_features(
            df=df_fe,
            feature_cols=W_COLS + XS_COLS,
            save_output=True
        )

        print("\nSUCCESS: scaler.py completed", flush=True)
        print("Scaled shape:", df_scaled.shape, flush=True)
        print(df_scaled.head(), flush=True)

    except Exception as e:
        log_error(e)