import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

CAUSAL_RULES = {
    "fuel_flow": "Fuel flow deviation may affect combustion stability.",
    "combustor_temperature": "Combustor temperature deviation may indicate combustion inefficiency.",
    "core_speed": "Core speed deviation may indicate compressor or shaft behavior changes.",
    "engine_pressure_ratio": "Engine pressure ratio deviation may indicate pressure performance issues.",
    "static_pressure_hpc": "Static HPC pressure deviation may indicate compressor pressure instability.",
    "fan_speed": "Fan speed deviation may indicate fan system instability.",
    "corrected_fan_speed": "Corrected fan speed deviation may indicate fan speed correction abnormality.",
    "corrected_core_speed": "Corrected core speed deviation may indicate core speed correction abnormality.",
    "high_pressure_turbine_temp": "High-pressure turbine temperature deviation may indicate turbine thermal stress.",
    "low_pressure_turbine_temp": "Low-pressure turbine temperature deviation may indicate turbine exhaust instability.",
    "fan_inlet_temperature": "Fan inlet temperature deviation may indicate abnormal intake condition.",
    "fan_outlet_temperature": "Fan outlet temperature deviation may indicate fan thermal behavior change.",
    "low_pressure_compressor_temp": "Low-pressure compressor temperature deviation may indicate compressor thermal drift.",
    "high_pressure_compressor_temp": "High-pressure compressor temperature deviation may indicate compressor thermal stress."
}


def explain_causal_effect(sensor):
    return CAUSAL_RULES.get(sensor, "No causal rule available for this sensor.")


if __name__ == "__main__":
    print(explain_causal_effect("fuel_flow"), flush=True)