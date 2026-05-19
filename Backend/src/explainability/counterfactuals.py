import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.utils import log, log_error


def generate_counterfactual(row, sensor):
    actual = row[sensor]
    expected = row[f"expected_{sensor}"]
    diff = actual - expected

    return (
        f"For {sensor}, actual value was {actual:.4f}, "
        f"Digital Twin expected {expected:.4f}, "
        f"difference was {diff:.4f}."
    )


if __name__ == "__main__":
    try:
        import pandas as pd
        row = pd.Series({"temp": 10, "expected_temp": 7})
        print(generate_counterfactual(row, "temp"), flush=True)
    except Exception as e:
        log_error(e)