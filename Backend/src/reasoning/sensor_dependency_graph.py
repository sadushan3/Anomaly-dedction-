import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

SENSOR_DEPENDENCIES = {
    "fuel_flow": ["combustor_temperature", "high_pressure_turbine_temp"],
    "combustor_temperature": ["high_pressure_turbine_temp", "low_pressure_turbine_temp"],
    "core_speed": ["engine_pressure_ratio", "corrected_core_speed"],
    "fan_speed": ["corrected_fan_speed", "fan_outlet_temperature"],
    "engine_pressure_ratio": ["static_pressure_hpc"],
    "static_pressure_hpc": ["high_pressure_compressor_temp"]
}


def get_dependencies(sensor):
    return SENSOR_DEPENDENCIES.get(sensor, [])


if __name__ == "__main__":
    print(get_dependencies("fuel_flow"), flush=True)