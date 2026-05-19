import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.utils import log, log_error


SENSOR_GROUPS = {
    "temperature": [
        "fan_inlet_temperature",
        "fan_outlet_temperature",
        "combustor_temperature",
        "high_pressure_turbine_temp",
        "low_pressure_turbine_temp"
    ],
    "speed": [
        "fan_speed",
        "core_speed",
        "corrected_fan_speed",
        "corrected_core_speed"
    ],
    "pressure": [
        "engine_pressure_ratio",
        "static_pressure_hpc"
    ],
    "fuel": [
        "fuel_flow"
    ]
}


def get_sensor_group(sensor_name):
    for group, sensors in SENSOR_GROUPS.items():
        if sensor_name in sensors:
            return group
    return "unknown"


if __name__ == "__main__":
    try:
        test_sensors = [
            "fan_inlet_temperature",
            "combustor_temperature",
            "fan_speed",
            "core_speed",
            "engine_pressure_ratio",
            "static_pressure_hpc",
            "fuel_flow"
        ]

        for sensor in test_sensors:
            print(sensor, "→", get_sensor_group(sensor), flush=True)

    except Exception as e:
        log_error(e)