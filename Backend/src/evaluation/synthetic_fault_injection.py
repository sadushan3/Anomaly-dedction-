import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))


def inject_fault(df, sensor_col, start_ratio=0.7, magnitude=0.2):
    df = df.copy()
    start = int(len(df) * start_ratio)

    df["synthetic_fault"] = 0
    df.loc[start:, sensor_col] = df.loc[start:, sensor_col] * (1 + magnitude)
    df.loc[start:, "synthetic_fault"] = 1

    return df


if __name__ == "__main__":
    import pandas as pd
    df = pd.DataFrame({"temp": [10] * 10})
    print(inject_fault(df, "temp"), flush=True)