import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import json
from pathlib import Path

from config.config import OUTPUT_DIR
from src.utils import log, log_error


def save_feedback(feedback):
    log("save_feedback started")

    file = OUTPUT_DIR / "feedback" / "feedback.json"
    file.parent.mkdir(parents=True, exist_ok=True)

    data = []

    if file.exists():
        data = json.loads(file.read_text())

    data.append(feedback)

    file.write_text(json.dumps(data, indent=4))

    log(f"Feedback saved to: {file}")
    return file


if __name__ == "__main__":
    try:
        # Example real feedback structure
        feedback = {
            "alert_id": 1,
            "severity": "Critical",
            "feedback": "false_positive",
            "comment": "Sensor spike was due to maintenance"
        }

        print(save_feedback(feedback), flush=True)

    except Exception as e:
        log_error(e)