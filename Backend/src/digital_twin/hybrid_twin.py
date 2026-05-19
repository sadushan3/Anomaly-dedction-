import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.utils import log, log_error


def combine_twin_outputs(df, rf_col, lstm_col):
    log("combine_twin_outputs started")
    df = df.copy()

    df["hybrid_expected_value"] = 0.5 * df[rf_col] + 0.5 * df[lstm_col]

    log("Hybrid twin output created")
    return df


if __name__ == "__main__":
    try:
        import pandas as pd
        df = pd.DataFrame({"rf": [1, 2, 3], "lstm": [2, 3, 4]})
        print(combine_twin_outputs(df, "rf", "lstm"), flush=True)
    except Exception as e:
        log_error(e)