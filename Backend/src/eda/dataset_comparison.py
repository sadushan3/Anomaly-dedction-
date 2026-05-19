import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.utils import log, log_error


def compare_dataset_sections(df, sensor_cols):
    log("compare_dataset_sections started")

    result = df[sensor_cols].describe().T
    log("Dataset comparison completed")
    return result


if __name__ == "__main__":
    try:
        import pandas as pd
        df = pd.DataFrame({"s1": [1, 2, 3], "s2": [4, 5, 6]})
        print(compare_dataset_sections(df, ["s1", "s2"]), flush=True)
    except Exception as e:
        log_error(e)