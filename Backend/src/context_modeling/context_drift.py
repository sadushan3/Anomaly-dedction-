import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("context_drift.py started", flush=True)

from config.config import OUTPUT_DIR
from src.utils import log, log_error, save_csv


def detect_context_drift(df, context_col="operating_context", window=100, save_output=False):
    log("detect_context_drift started")
    log(f"Input shape: {df.shape}")
    log(f"Context column: {context_col}")
    log(f"Rolling window: {window}")

    df = df.copy()

    if context_col not in df.columns:
        raise KeyError(f"Missing context column: {context_col}")

    df["context_change"] = df[context_col].diff().fillna(0)

    df["context_drift_score"] = (
        df["context_change"].abs().rolling(window, min_periods=1).mean()
    )

    log("Context drift detected")
    log("Context drift score summary:")
    print(df["context_drift_score"].describe(), flush=True)

    print(df[[context_col, "context_change", "context_drift_score"]].head(), flush=True)

    if save_output:
        output_path = OUTPUT_DIR / "context" / "context_drift_data.csv"
        save_csv(df, output_path, "Context drift data")

    log("detect_context_drift completed")
    return df


if __name__ == "__main__":
    try:
        from config.config import W_COLS, XS_COLS
        from src.data_preprocessing.data_loader import load_dataset
        from src.data_preprocessing.cleaner import clean_data
        from src.data_preprocessing.scaler import scale_features
        from src.context_modeling.kmeans_context import train_context_model
        from src.context_modeling.operating_mode_detector import label_operating_modes

        print("RUNNING context_drift.py DIRECTLY", flush=True)

        df = load_dataset(save_output=True)
        df = clean_data(df, save_output=True)
        df, _ = scale_features(df, W_COLS + XS_COLS, save_output=True)

        df, _ = train_context_model(
            df=df,
            context_cols=W_COLS,
            save_output=True
        )

        df = label_operating_modes(
            df=df,
            context_col="operating_context",
            save_output=True
        )

        df = detect_context_drift(
            df=df,
            context_col="operating_context",
            window=100,
            save_output=True
        )

        print("\nSUCCESS: context_drift.py completed", flush=True)
        print("Context drift shape:", df.shape, flush=True)
        print(df[["time_index", "operating_context", "context_drift_score"]].head(), flush=True)

    except Exception as e:
        log_error(e)