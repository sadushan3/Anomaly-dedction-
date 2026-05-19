import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("twin_comparator.py started", flush=True)

from src.utils import log, log_error


def compare_actual_vs_twin(df, sensor_cols):
    log("compare_actual_vs_twin started")

    df = df.copy()

    comparison_cols = []

    for sensor in sensor_cols:
        expected_col = f"expected_{sensor}"
        error_col = f"comparison_error_{sensor}"

        if expected_col not in df.columns:
            raise KeyError(f"Missing expected column: {expected_col}")

        df[error_col] = df[sensor] - df[expected_col]
        comparison_cols.append(error_col)

    log(f"Comparison columns created: {len(comparison_cols)}")
    print(df[comparison_cols].head(), flush=True)

    return df, comparison_cols


if __name__ == "__main__":
    try:
        from config.config import W_COLS, XS_COLS
        from src.data_preprocessing.data_loader import load_dataset
        from src.data_preprocessing.cleaner import clean_data
        from src.data_preprocessing.scaler import scale_features
        from src.context_modeling.kmeans_context import train_context_model
        from src.digital_twin.twin_model_rf import train_rf_digital_twin, predict_expected_sensors

        df = load_dataset(1000)
        df = clean_data(df)
        df, _ = scale_features(df, W_COLS + XS_COLS)
        df, _ = train_context_model(df, W_COLS)

        twin_inputs = W_COLS + ["operating_context"]
        model = train_rf_digital_twin(df, twin_inputs, XS_COLS)
        df = predict_expected_sensors(model, df, twin_inputs, XS_COLS)

        df, cols = compare_actual_vs_twin(df, XS_COLS)

        print("SUCCESS: twin_comparator.py completed", flush=True)
    except Exception as e:
        log_error(e)