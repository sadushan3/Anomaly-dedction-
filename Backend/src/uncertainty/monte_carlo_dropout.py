import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("monte_carlo_dropout.py started", flush=True)

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from config.config import MODEL_DIR
from src.utils import log, log_error


def build_mc_dropout_model(input_dim, output_dim):
    log("build_mc_dropout_model started")

    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(64, activation="relu")(inputs)
    x = layers.Dropout(0.3)(x, training=True)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x, training=True)
    outputs = layers.Dense(output_dim)(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")

    model.summary()

    return model


def train_mc_dropout_model(df, input_cols, target_cols, epochs=5):
    log("train_mc_dropout_model started")

    X = df[input_cols].values.astype("float32")
    y = df[target_cols].values.astype("float32")

    log(f"X shape: {X.shape}")
    log(f"y shape: {y.shape}")

    model = build_mc_dropout_model(
        input_dim=len(input_cols),
        output_dim=len(target_cols)
    )

    model.fit(X, y, epochs=epochs, batch_size=64, verbose=1)

    model_path = MODEL_DIR / "mc_dropout_model.keras"
    model.save(model_path)

    log(f"Monte Carlo Dropout model saved to: {model_path}")

    return model


def predict_with_uncertainty(model, X, n_samples=30):
    log("predict_with_uncertainty started")

    predictions = []

    for i in range(n_samples):
        pred = model(X, training=True).numpy()
        predictions.append(pred)

        if (i + 1) % 5 == 0:
            log(f"MC sample {i + 1}/{n_samples} completed")

    predictions = np.array(predictions)

    mean_prediction = predictions.mean(axis=0)
    uncertainty = predictions.std(axis=0)

    log(f"Mean prediction shape: {mean_prediction.shape}")
    log(f"Uncertainty shape: {uncertainty.shape}")

    return mean_prediction, uncertainty


def calculate_uncertainty_score(uncertainty):
    log("calculate_uncertainty_score started")

    score = uncertainty.mean(axis=1)

    log("Uncertainty score summary:")
    print({
        "min": float(score.min()),
        "max": float(score.max()),
        "mean": float(score.mean())
    }, flush=True)

    return score


if __name__ == "__main__":
    try:
        from src.data_preprocessing.data_loader import load_dataset
        from src.data_preprocessing.cleaner import clean_data
        from src.data_preprocessing.scaler import scale_features
        from config.config import W_COLS, XS_COLS

        df = load_dataset(2000)
        df = clean_data(df)
        df, _ = scale_features(df, W_COLS + XS_COLS)

        model = train_mc_dropout_model(
            df=df,
            input_cols=W_COLS,
            target_cols=XS_COLS,
            epochs=2
        )

        X_test = df[W_COLS].values.astype("float32")[:100]

        mean_pred, uncertainty = predict_with_uncertainty(
            model=model,
            X=X_test,
            n_samples=10
        )

        score = calculate_uncertainty_score(uncertainty)

        print("Mean prediction sample:", mean_pred[:2], flush=True)
        print("Uncertainty score sample:", score[:10], flush=True)
        print("SUCCESS: monte_carlo_dropout.py completed", flush=True)

    except Exception as e:
        log_error(e)