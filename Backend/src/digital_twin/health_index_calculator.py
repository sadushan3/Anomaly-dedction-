import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("health_index_calculator.py started", flush=True)

from src.utils import log, log_error


def calculate_health_index(df, residual_col="residual_magnitude"):
    log("calculate_health_index started")

    df = df.copy()

    min_val = df[residual_col].min()
    max_val = df[residual_col].max()

    df["normalized_severity"] = (
        (df[residual_col] - min_val) / (max_val - min_val + 1e-8)
    )

    df["health_index"] = 100 - (df["normalized_severity"] * 100)
    df["health_index"] = df["health_index"].clip(0, 100)

    log("Health index summary:")
    print(df["health_index"].describe(), flush=True)

    return df


if __name__ == "__main__":
    try:
        from config.config import RAW_DATA_DIR, DATASET_FILE, DATASET_ID, MAX_ROWS, W_COLS, XS_COLS
        from src.data_preprocessing.h5_reader import read_single_h5_file
        from src.data_preprocessing.cleaner import clean_data
        from src.data_preprocessing.scaler import scale_features
        from src.context_modeling.kmeans_context import train_context_model
        from src.digital_twin.twin_model_rf import train_rf_digital_twin, predict_expected_sensors
        from src.digital_twin.residual_calculator import calculate_residuals

        print("RUNNING health_index_calculator.py DIRECTLY", flush=True)

        df = read_single_h5_file(RAW_DATA_DIR / DATASET_FILE, DATASET_ID, max_rows=MAX_ROWS)
        df = clean_data(df)
        df, scaler = scale_features(df, W_COLS + XS_COLS)
        df, context_model = train_context_model(df, W_COLS)

        twin_inputs = W_COLS + ["operating_context"]
        model = train_rf_digital_twin(df, twin_inputs, XS_COLS)
        df = predict_expected_sensors(model, df, twin_inputs, XS_COLS)
        df, residual_cols = calculate_residuals(df, XS_COLS)

        df = calculate_health_index(df)

        print("SUCCESS: health_index_calculator.py completed", flush=True)
        print(df[["residual_magnitude", "health_index"]].head(), flush=True)

    except Exception as e:
        log_error(e)