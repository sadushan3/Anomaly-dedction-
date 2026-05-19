import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("kmeans_context.py started", flush=True)

import joblib
from sklearn.cluster import KMeans

from config.config import MODEL_DIR, PROCESSED_DIR, N_CONTEXT_CLUSTERS, RANDOM_STATE
from src.utils import log, log_error, save_csv


def train_context_model(df, context_cols, save_output=False):
    log("train_context_model started")
    log(f"Input shape: {df.shape}")
    log(f"Context columns: {context_cols}")

    df = df.copy()

    missing_cols = [col for col in context_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing context columns: {missing_cols}")

    model = KMeans(
        n_clusters=N_CONTEXT_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=10
    )

    df["operating_context"] = model.fit_predict(df[context_cols])

    log("Context distribution:")
    print(df["operating_context"].value_counts(), flush=True)

    model_path = MODEL_DIR / "kmeans.pkl"
    joblib.dump(model, model_path)

    log(f"KMeans saved to: {model_path}")

    if save_output:
        output_path = PROCESSED_DIR / "context_labeled_data.csv"
        save_csv(df, output_path, "Context labeled data")

    log("train_context_model completed")
    return df, model


if __name__ == "__main__":
    try:
        from config.config import W_COLS, XS_COLS
        from src.data_preprocessing.data_loader import load_dataset
        from src.data_preprocessing.cleaner import clean_data
        from src.data_preprocessing.scaler import scale_features

        print("RUNNING kmeans_context.py DIRECTLY", flush=True)

        df = load_dataset(save_output=True)
        df = clean_data(df, save_output=True)
        df, scaler = scale_features(df, W_COLS + XS_COLS, save_output=True)

        df_context, model = train_context_model(
            df=df,
            context_cols=W_COLS,
            save_output=True
        )

        print("\nSUCCESS: kmeans_context.py completed", flush=True)
        print("Context labeled shape:", df_context.shape, flush=True)
        print(df_context[["time_index", "operating_context"]].head(), flush=True)

    except Exception as e:
        log_error(e)