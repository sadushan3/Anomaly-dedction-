import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

print("threshold_adapter.py started", flush=True)

from src.utils import log


def adjust_threshold(current_threshold, feedback):
    """
    Adjust threshold based on feedback
    """

    log(f"Current threshold: {current_threshold}, Feedback: {feedback}")

    if feedback == "false_positive":
        # too sensitive → increase threshold
        new_threshold = current_threshold + 0.02

    elif feedback == "missed_anomaly":
        # not sensitive enough → decrease threshold
        new_threshold = current_threshold - 0.02

    else:
        new_threshold = current_threshold

    # keep within safe range
    new_threshold = max(0.5, min(0.99, new_threshold))

    log(f"Adjusted threshold: {new_threshold}")

    return new_threshold


if __name__ == "__main__":
    print(adjust_threshold(0.7, "false_positive"))