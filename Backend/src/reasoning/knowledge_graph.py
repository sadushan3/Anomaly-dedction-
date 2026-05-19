import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

KNOWLEDGE_GRAPH = {
    "fuel_flow": "combustion_system",
    "combustor_temperature": "combustion_system",

    "fan_inlet_temperature": "fan_system",
    "fan_outlet_temperature": "fan_system",
    "fan_speed": "fan_system",
    "corrected_fan_speed": "fan_system",

    "core_speed": "core_system",
    "corrected_core_speed": "core_system",

    "engine_pressure_ratio": "pressure_system",
    "static_pressure_hpc": "compressor_pressure_system",

    "low_pressure_compressor_temp": "compressor_system",
    "high_pressure_compressor_temp": "compressor_system",

    "high_pressure_turbine_temp": "turbine_system",
    "low_pressure_turbine_temp": "turbine_system"
}


def map_sensor_to_component(sensor):
    return KNOWLEDGE_GRAPH.get(sensor, "unknown_component")


if __name__ == "__main__":
    print(map_sensor_to_component("fuel_flow"), flush=True)