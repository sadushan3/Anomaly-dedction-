from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = BASE_DIR / "data" / "raw" / "NASA_CMAPSS"
INTERIM_DIR = BASE_DIR / "data" / "interim"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

DATASET_FILE = "N-CMAPSS_DS01-005.h5"
DATASET_ID = "DS01_005"

MAX_ROWS = 1000000
RANDOM_STATE = 42
N_CONTEXT_CLUSTERS = 4

W_COLS = [
    "altitude",
    "mach_number",
    "throttle_resolver_angle",
    "ambient_temperature"
]

XS_COLS = [
    "fan_inlet_temperature",
    "fan_outlet_temperature",
    "low_pressure_compressor_temp",
    "high_pressure_compressor_temp",
    "combustor_temperature",
    "high_pressure_turbine_temp",
    "low_pressure_turbine_temp",
    "fan_speed",
    "core_speed",
    "engine_pressure_ratio",
    "static_pressure_hpc",
    "fuel_flow",
    "corrected_fan_speed",
    "corrected_core_speed"
]

for folder in [RAW_DATA_DIR, INTERIM_DIR, PROCESSED_DIR, MODEL_DIR, OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

print("CONFIG LOADED SUCCESSFULLY", flush=True)
print("Dataset path:", RAW_DATA_DIR / DATASET_FILE, flush=True)