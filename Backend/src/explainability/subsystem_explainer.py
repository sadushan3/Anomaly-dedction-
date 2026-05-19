import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.explainability.sensor_grouping import get_sensor_group
from src.utils import log_error


def explain_subsystem(top_sensors):
    groups = [get_sensor_group(sensor) for sensor, _ in top_sensors]
    unique_groups = list(set(groups))

    return f"Affected subsystem groups: {', '.join(unique_groups)}"


if __name__ == "__main__":
    try:
        test = [("fuel_flow", 5), ("combustor_temperature", 3)]
        print(explain_subsystem(test), flush=True)
    except Exception as e:
        log_error(e)