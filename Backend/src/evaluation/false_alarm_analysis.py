import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))


def calculate_false_alarm_rate(df):
    if "feedback" not in df.columns:
        return "feedback column not available"

    false_alarms = len(df[df["feedback"] == "rejected"])
    total_alerts = len(df)

    return false_alarms / total_alerts if total_alerts > 0 else 0


if __name__ == "__main__":
    import pandas as pd
    df = pd.DataFrame({"feedback": ["accepted", "rejected", "rejected"]})
    print(calculate_false_alarm_rate(df), flush=True)