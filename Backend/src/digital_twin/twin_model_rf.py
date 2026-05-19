import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("twin_model_rf.py started", flush=True)

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

from config.config import MODEL_DIR, RANDOM_STATE
from src.utils import log, log_error


def train_rf_digital_twin(df, input_cols, target_cols):
    log("train_rf_digital_twin started")
    log(f"Input shape: {df.shape}")
    log(f"Input columns: {input_cols}")
    log(f"Target count: {len(target_cols)}")

    X = df[input_cols]
    y = df[target_cols]

    log(f"X shape: {X.shape}")
    log(f"y shape: {y.shape}")

    model = MultiOutputRegressor(
        RandomForestRegressor(
            n_estimators=30,
            max_depth=12,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1
        )
    )

    log("Random Forest training started")
    model.fit(X, y)
    log("Random Forest training completed")

    model_path = MODEL_DIR / "random_forest_twin.pkl"
    joblib.dump(model, model_path)

    log(f"Digital Twin model saved to: {model_path}")

    return model


def predict_expected_sensors(model, df, input_cols, target_cols):
    log("predict_expected_sensors started")

    df = df.copy()
    predictions = model.predict(df[input_cols])

    log(f"Predictions shape: {predictions.shape}")

    for i, col in enumerate(target_cols):
        df[f"expected_{col}"] = predictions[:, i]

    log(f"Expected sensor values added. New shape: {df.shape}")

    return df


if __name__ == "__main__":
    try:
        from config.config import RAW_DATA_DIR, DATASET_FILE, DATASET_ID, MAX_ROWS, W_COLS, XS_COLS
        from src.data_preprocessing.h5_reader import read_single_h5_file
        from src.data_preprocessing.cleaner import clean_data
        from src.data_preprocessing.scaler import scale_features
        from src.context_modeling.kmeans_context import train_context_model

        print("RUNNING twin_model_rf.py DIRECTLY", flush=True)

        df = read_single_h5_file(RAW_DATA_DIR / DATASET_FILE, DATASET_ID, max_rows=MAX_ROWS)
        df = clean_data(df)
        df, scaler = scale_features(df, W_COLS + XS_COLS)
        df, context_model = train_context_model(df, W_COLS)

        twin_inputs = W_COLS + ["operating_context"]

        model = train_rf_digital_twin(df, twin_inputs, XS_COLS)
        df = predict_expected_sensors(model, df, twin_inputs, XS_COLS)

        print("SUCCESS: twin_model_rf.py completed", flush=True)
        print(df.head(), flush=True)

    except Exception as e:
        log_error(e)