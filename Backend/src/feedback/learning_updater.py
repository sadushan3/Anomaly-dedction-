import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))


def update_learning_status(feedback):
    if feedback == "accepted":
        return "Pattern confirmed anomaly"
    if feedback == "false_positive":
        return "False alarm detected"
    if feedback == "missed_anomaly":
        return "Missed anomaly — needs improvement"
    return "Feedback pending"


if __name__ == "__main__":
    print(update_learning_status("accepted"), flush=True)