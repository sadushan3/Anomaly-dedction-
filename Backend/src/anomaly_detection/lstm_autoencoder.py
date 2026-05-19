import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("lstm_autoencoder.py started", flush=True)

import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

from tensorflow.keras import layers, models
from sklearn.preprocessing import RobustScaler

from config.config import OUTPUT_DIR, MODEL_DIR, XS_COLS
from src.utils import log, log_error, save_csv


def get_lstm_ae_features(df):
    log("get_lstm_ae_features started")

    engineered_cols = [
        col for col in df.columns
        if "_roll_mean" in col or "_roll_std" in col or "_delta" in col
    ]

    feature_cols = XS_COLS + engineered_cols
    feature_cols = list(dict.fromkeys([col for col in feature_cols if col in df.columns]))

    log(f"LSTM Autoencoder feature count: {len(feature_cols)}")
    print(feature_cols[:20], flush=True)

    return feature_cols


def scale_ae_features(df, feature_cols):
    log("scale_ae_features started")

    df = df.copy()

    scaler = RobustScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    scaler_path = MODEL_DIR / "lstm_autoencoder_scaler.pkl"
    joblib.dump(scaler, scaler_path)

    log(f"LSTM Autoencoder scaler saved to: {scaler_path}")
    return df, scaler


def create_autoencoder_sequences(df, feature_cols, window_size=30):
    log("create_autoencoder_sequences started")

    values = df[feature_cols].values.astype(np.float32)
    sequences = []

    total_sequences = len(values) - window_size
    log(f"Total AE sequences: {total_sequences}")

    for i in range(total_sequences):
        sequences.append(values[i:i + window_size])

        if i % 100000 == 0:
            log(f"Created AE sequences: {i}/{total_sequences}")

    sequences = np.array(sequences, dtype=np.float32)

    log(f"Autoencoder sequences shape: {sequences.shape}")
    return sequences


def build_lstm_autoencoder(window_size, n_features):
    log("build_lstm_autoencoder started")

    model = models.Sequential([
        layers.Input(shape=(window_size, n_features)),
        layers.LSTM(64, activation="tanh", return_sequences=False),
        layers.Dropout(0.2),
        layers.RepeatVector(window_size),
        layers.LSTM(64, activation="tanh", return_sequences=True),
        layers.Dropout(0.2),
        layers.TimeDistributed(layers.Dense(n_features))
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )

    model.summary()
    return model


def train_lstm_autoencoder(df, feature_cols, window_size=30, epochs=10, batch_size=32):
    log("train_lstm_autoencoder started")

    sequences = create_autoencoder_sequences(df, feature_cols, window_size)

    model = build_lstm_autoencoder(
        window_size=window_size,
        n_features=len(feature_cols)
    )

    best_model_path = MODEL_DIR / "best_lstm_autoencoder.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]

    history = model.fit(
        sequences,
        sequences,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )

    model_path = MODEL_DIR / "lstm_autoencoder.keras"
    model.save(model_path)

    log(f"LSTM Autoencoder saved to: {model_path}")
    log(f"Best LSTM Autoencoder saved to: {best_model_path}")

    return model, sequences, history


def calculate_lstm_reconstruction_error(model, sequences):
    log("calculate_lstm_reconstruction_error started")

    reconstructed = model.predict(sequences, batch_size=32, verbose=1)
    errors = np.mean(np.square(sequences - reconstructed), axis=(1, 2))

    log("Reconstruction error summary:")
    print({
        "min": float(errors.min()),
        "max": float(errors.max()),
        "mean": float(errors.mean())
    }, flush=True)

    return errors


if __name__ == "__main__":
    try:
        print("RUNNING lstm_autoencoder.py DIRECTLY", flush=True)

        input_path = OUTPUT_DIR / "anomaly" / "isolation_forest_results.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                f"{input_path} not found. Run isolation_forest.py first."
            )

        df = pd.read_csv(input_path)
        log(f"Loaded Isolation Forest results. Shape: {df.shape}")

        # Safe for 8GB RAM
        MAX_AE_ROWS = 300000

        if len(df) > MAX_AE_ROWS:
            df = df.iloc[:MAX_AE_ROWS].reset_index(drop=True)
            log(f"Reduced dataset for LSTM Autoencoder. New shape: {df.shape}")

        feature_cols = get_lstm_ae_features(df)

        # Important fix: scale all AE features before sequence creation
        df, ae_scaler = scale_ae_features(df, feature_cols)

        window_size = 30

        model, sequences, history = train_lstm_autoencoder(
            df=df,
            feature_cols=feature_cols,
            window_size=window_size,
            epochs=10,
            batch_size=32
        )

        errors = calculate_lstm_reconstruction_error(model, sequences)

        df_result = df.iloc[window_size:].reset_index(drop=True).copy()
        df_result["lstm_ae_error"] = errors

        threshold = df_result["lstm_ae_error"].quantile(0.99)
        df_result["lstm_ae_threshold"] = threshold
        df_result["lstm_ae_anomaly"] = (
            df_result["lstm_ae_error"] >= threshold
        ).astype(int)

        log(f"LSTM Autoencoder anomaly threshold: {threshold}")
        log("LSTM Autoencoder anomaly distribution:")
        print(df_result["lstm_ae_anomaly"].value_counts(), flush=True)

        save_csv(
            df_result,
            OUTPUT_DIR / "anomaly" / "lstm_autoencoder_results.csv",
            "LSTM Autoencoder results"
        )

        print("\nSUCCESS: lstm_autoencoder.py completed", flush=True)
        print(df_result[["lstm_ae_error", "lstm_ae_anomaly"]].head(), flush=True)

    except Exception as e:
        log_error(e)