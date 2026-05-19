import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("visualization.py started", flush=True)

import matplotlib.pyplot as plt
from config.config import OUTPUT_DIR
from src.utils import log, log_error


def save_line_plot(df, x_col, y_col, filename):
    log(f"save_line_plot started for {y_col}")

    path = OUTPUT_DIR / "eda"
    path.mkdir(parents=True, exist_ok=True)

    save_path = path / filename

    plt.figure(figsize=(12, 5))
    plt.plot(df[x_col], df[y_col])
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(f"{y_col} over {x_col}")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    log(f"Line plot saved to: {save_path}")
    return save_path


def save_histogram(df, col, filename):
    log(f"save_histogram started for {col}")

    path = OUTPUT_DIR / "eda"
    path.mkdir(parents=True, exist_ok=True)

    save_path = path / filename

    plt.figure(figsize=(8, 5))
    plt.hist(df[col], bins=40)
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.title(f"Distribution of {col}")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    log(f"Histogram saved to: {save_path}")
    return save_path


def save_correlation_heatmap(df, cols, filename="correlation_heatmap.png"):
    log("save_correlation_heatmap started")

    path = OUTPUT_DIR / "eda"
    path.mkdir(parents=True, exist_ok=True)

    save_path = path / filename

    corr = df[cols].corr()

    plt.figure(figsize=(12, 10))
    plt.imshow(corr)
    plt.colorbar()
    plt.xticks(range(len(cols)), cols, rotation=90)
    plt.yticks(range(len(cols)), cols)
    plt.title("Sensor Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    log(f"Correlation heatmap saved to: {save_path}")
    return save_path


if __name__ == "__main__":
    try:
        from src.data_preprocessing.data_loader import load_dataset
        from config.config import XS_COLS

        df = load_dataset(1000)

        save_line_plot(df, "time_index", XS_COLS[0], "sample_sensor_trend.png")
        save_histogram(df, XS_COLS[0], "sample_sensor_histogram.png")
        save_correlation_heatmap(df, XS_COLS[:6], "sample_correlation_heatmap.png")

        print("SUCCESS: visualization.py completed", flush=True)

    except Exception as e:
        log_error(e)