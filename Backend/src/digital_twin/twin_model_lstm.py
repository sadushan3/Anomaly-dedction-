import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("twin_model_lstm.py started", flush=True)

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from config.config import MODEL_DIR
from src.utils import log, log_error


def create_lstm_sequences(df, feature_cols, target_cols, window_size=50):
    log("create_lstm_sequences started")
    log(f"Input dataframe shape: {df.shape}")
    log(f"Feature columns count: {len(feature_cols)}")
    log(f"Target columns count: {len(target_cols)}")
    log(f"Window size: {window_size}")

    values_x = df[feature_cols].values.astype(np.float32)
    values_y = df[target_cols].values.astype(np.float32)

    X, y = [], []

    total_sequences = len(df) - window_size
    log(f"Total sequences to create: {total_sequences}")

    for i in range(total_sequences):
        X.append(values_x[i:i + window_size])
        y.append(values_y[i + window_size])

        if i % 100000 == 0:
            log(f"Created sequences: {i}/{total_sequences}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    log(f"LSTM X shape: {X.shape}")
    log(f"LSTM y shape: {y.shape}")
    log("create_lstm_sequences completed")

    return X, y


def build_lstm_twin(window_size, n_features, n_outputs):
    log("build_lstm_twin started")
    log(f"window_size: {window_size}")
    log(f"n_features: {n_features}")
    log(f"n_outputs: {n_outputs}")

    model = models.Sequential([
        layers.Input(shape=(window_size, n_features)),

        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.2),

        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.2),

        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),

        layers.Dense(64, activation="relu"),
        layers.Dropout(0.1),

        layers.Dense(n_outputs)
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )

    model.summary()

    log("build_lstm_twin completed")
    return model


def train_lstm_twin(
    df,
    feature_cols,
    target_cols,
    window_size=50,
    epochs=8,
    batch_size=64
):
    log("train_lstm_twin started")
    log(f"Training dataframe shape: {df.shape}")
    log(f"Epochs: {epochs}")
    log(f"Batch size: {batch_size}")
    log(f"Window size: {window_size}")
    X, y = create_lstm_sequences(
        df=df,
        feature_cols=feature_cols,
        target_cols=target_cols,
        window_size=window_size
    )

    model = build_lstm_twin(
        window_size=window_size,
        n_features=len(feature_cols),
        n_outputs=len(target_cols)
    )

    best_model_path = MODEL_DIR / "best_lstm_twin.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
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

    log("Model training started")

    history = model.fit(
        X,
        y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )

    log("Model training completed")

    model_path = MODEL_DIR / "lstm_twin.keras"
    model.save(model_path)

    log(f"Final LSTM Twin saved to: {model_path}")
    log(f"Best LSTM Twin saved to: {best_model_path}")

    return model, history


if __name__ == "__main__":
    try:
        from config.config import W_COLS, XS_COLS
        from src.data_preprocessing.data_loader import load_dataset
        from src.data_preprocessing.cleaner import clean_data
        from src.data_preprocessing.scaler import scale_features

        log("Running twin_model_lstm.py directly")

        df = load_dataset(1000000)

        log(f"Loaded dataset shape: {df.shape}")

        df = clean_data(df)
        log(f"After cleaning shape: {df.shape}")

        df, _ = scale_features(df, W_COLS + XS_COLS)
        log(f"After scaling shape: {df.shape}")

        model, history = train_lstm_twin(
            df=df,
            feature_cols=W_COLS + XS_COLS,
            target_cols=XS_COLS,
            window_size=50,
            epochs=8,
            batch_size=64
        )

        log("Training history keys:")
        print(history.history.keys(), flush=True)

        log("Final training loss:")
        print(history.history["loss"][-1], flush=True)

        log("Final validation loss:")
        print(history.history["val_loss"][-1], flush=True)

        print("SUCCESS: twin_model_lstm.py completed", flush=True)

    except Exception as e:
        log_error(e)