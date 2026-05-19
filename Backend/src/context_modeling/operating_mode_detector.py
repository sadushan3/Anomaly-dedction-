import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("operating_mode_detector.py started", flush=True)

from config.config import PROCESSED_DIR
from src.utils import log, log_error, save_csv


def label_operating_modes(df, context_col="operating_context", save_output=False):
    log("label_operating_modes started")
    log(f"Input shape: {df.shape}")

    df = df.copy()

    if context_col not in df.columns:
        raise KeyError(f"Missing context column: {context_col}")

    mode_names = {
        0: "Low Load Mode",
        1: "Medium Load Mode",
        2: "High Load Mode",
        3: "Extreme Operating Mode"
    }

    df["operating_mode_name"] = df[context_col].map(mode_names).fillna("Unknown Mode")

    log("Operating mode labels added")
    log("Operating mode distribution:")
    print(df["operating_mode_name"].value_counts(), flush=True)

    print(df[[context_col, "operating_mode_name"]].head(), flush=True)

    if save_output:
        output_path = PROCESSED_DIR / "operating_modes_data.csv"
        save_csv(df, output_path, "Operating modes data")

    log("label_operating_modes completed")
    return df


if __name__ == "__main__":
    try:
        from config.config import W_COLS, XS_COLS
        from src.data_preprocessing.data_loader import load_dataset
        from src.data_preprocessing.cleaner import clean_data
        from src.data_preprocessing.scaler import scale_features
        from src.context_modeling.kmeans_context import train_context_model

        print("RUNNING operating_mode_detector.py DIRECTLY", flush=True)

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

        print("\nSUCCESS: operating_mode_detector.py completed", flush=True)
        print("Operating modes shape:", df.shape, flush=True)
        print(df[["time_index", "operating_context", "operating_mode_name"]].head(), flush=True)

    except Exception as e:
        log_error(e)