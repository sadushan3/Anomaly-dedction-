import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("summary_stats.py started", flush=True)

from src.utils import log, log_error


def generate_summary(df):
    log("generate_summary started")

    summary = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "missing_values_total": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe().T
    }

    log(f"Shape: {summary['shape']}")
    log(f"Missing values: {summary['missing_values_total']}")
    log(f"Duplicate rows: {summary['duplicate_rows']}")

    print("\nColumns:", flush=True)
    print(summary["columns"], flush=True)

    print("\nNumeric Summary:", flush=True)
    print(summary["numeric_summary"], flush=True)

    log("generate_summary completed")
    return summary


if __name__ == "__main__":
    try:
        from src.data_preprocessing.data_loader import load_dataset

        df = load_dataset(1000)
        summary = generate_summary(df)

        print("SUCCESS: summary_stats.py completed", flush=True)

    except Exception as e:
        log_error(e)