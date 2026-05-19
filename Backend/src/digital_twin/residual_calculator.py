import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("residual_calculator.py started", flush=True)

import numpy as np
from tensorflow.keras.models import load_model

from config.config import OUTPUT_DIR, MODEL_DIR, W_COLS, XS_COLS
from src.utils import log, log_error, save_csv


def create_lstm_input_sequences(df, feature_cols, window_size=50):
    log("create_lstm_input_sequences started")

    values = df[feature_cols].values.astype(np.float32)
    X = []

    total_sequences = len(values) - window_size
    log(f"Total sequences to create: {total_sequences}")

    for i in range(total_sequences):
        X.append(values[i:i + window_size])

        if i % 100000 == 0:
            log(f"Created prediction sequences: {i}/{total_sequences}")

    X = np.array(X, dtype=np.float32)

    log(f"LSTM prediction input shape: {X.shape}")
    return X


def calculate_lstm_residuals(df, predictions, sensor_cols, window_size=50):
    log("calculate_lstm_residuals started")

    df = df.iloc[window_size:].reset_index(drop=True).copy()

    residual_cols = []

    for i, col in enumerate(sensor_cols):
        expected_col = f"expected_{col}"
        residual_col = f"residual_{col}"

        df[expected_col] = predictions[:, i]
        df[residual_col] = df[col] - df[expected_col]
        residual_cols.append(residual_col)

    df["residual_magnitude"] = np.sqrt(
        np.sum(df[residual_cols].values ** 2, axis=1)
    )

    log("Residual magnitude summary:")
    print(df["residual_magnitude"].describe(), flush=True)

    log("calculate_lstm_residuals completed")
    return df, residual_cols


if __name__ == "__main__":
    try:
        from src.data_preprocessing.data_loader import load_dataset
        from src.data_preprocessing.cleaner import clean_data
        from src.data_preprocessing.scaler import scale_features

        print("RUNNING residual_calculator.py DIRECTLY", flush=True)

        window_size = 50
        feature_cols = W_COLS + XS_COLS

        log("Loading dataset exactly like LSTM training...")
        df = load_dataset(1000000, save_output=False)
        log(f"Loaded dataset shape: {df.shape}")

        df = clean_data(df, save_output=False)
        log(f"After cleaning shape: {df.shape}")

        df, _ = scale_features(
            df=df,
            feature_cols=feature_cols,
            save_output=False
        )
        log(f"After scaling shape: {df.shape}")

        model_path = MODEL_DIR / "best_lstm_twin.keras"
        log(f"Loading LSTM Digital Twin model from: {model_path}")

        if not model_path.exists():
            raise FileNotFoundError(
                f"best_lstm_twin.keras not found at {model_path}. "
                "Run twin_model_lstm.py first."
            )

        model = load_model(model_path)
        log("LSTM Digital Twin loaded successfully")

        X = create_lstm_input_sequences(
            df=df,
            feature_cols=feature_cols,
            window_size=window_size
        )

        log("Predicting expected sensor values...")
        predictions = model.predict(X, batch_size=64, verbose=1)
        log(f"Predictions shape: {predictions.shape}")

        df, residual_cols = calculate_lstm_residuals(
            df=df,
            predictions=predictions,
            sensor_cols=XS_COLS,
            window_size=window_size
        )

        save_csv(
            df,
            OUTPUT_DIR / "anomaly" / "anomaly_ready_data.csv",
            "Anomaly-ready dataset"
        )

        save_csv(
            df[["time_index", "dataset_id"] + residual_cols + ["residual_magnitude"]],
            OUTPUT_DIR / "digital_twin" / "residuals.csv",
            "Digital Twin residuals"
        )

        print("\nSUCCESS: residual_calculator.py completed", flush=True)
        print(df[["residual_magnitude"]].head(), flush=True)

    except Exception as e:
        log_error(e)