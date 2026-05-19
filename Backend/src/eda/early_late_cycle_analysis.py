import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.utils import log, log_error


def compare_early_late(df, sensor_cols):
    log("compare_early_late started")
    split = int(len(df) * 0.3)

    early = df.iloc[:split]
    late = df.iloc[-split:]

    results = {}

    for col in sensor_cols:
        results[col] = {
            "early_mean": early[col].mean(),
            "late_mean": late[col].mean(),
            "difference": late[col].mean() - early[col].mean()
        }

    log("Early vs late analysis completed")
    return results


if __name__ == "__main__":
    try:
        import pandas as pd
        df = pd.DataFrame({"sensor": range(100)})
        print(compare_early_late(df, ["sensor"]), flush=True)
    except Exception as e:
        log_error(e)