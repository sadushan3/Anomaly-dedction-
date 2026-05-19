import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))


def validate_required_columns(df, required_cols):
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        return False, missing

    return True, []


if __name__ == "__main__":
    import pandas as pd
    df = pd.DataFrame({"a": [1], "b": [2]})
    print(validate_required_columns(df, ["a", "b", "c"]), flush=True)