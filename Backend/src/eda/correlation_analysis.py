import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import matplotlib.pyplot as plt
from src.utils import log, log_error


def plot_correlation(df, cols):
    log("plot_correlation started")

    corr = df[cols].corr()

    plt.figure(figsize=(10, 8))
    plt.imshow(corr)
    plt.colorbar()
    plt.xticks(range(len(cols)), cols, rotation=90)
    plt.yticks(range(len(cols)), cols)
    plt.title("Sensor Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    log("Correlation plot completed")
    return corr


if __name__ == "__main__":
    try:
        import pandas as pd
        df = pd.DataFrame({"a": [1, 2, 3], "b": [3, 2, 1], "c": [1, 1, 2]})
        print(plot_correlation(df, ["a", "b", "c"]), flush=True)
    except Exception as e:
        log_error(e)