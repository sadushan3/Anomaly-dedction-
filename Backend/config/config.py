from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    APP_NAME: str = "Explainable Health Monitoring Backend"
    APP_VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"

    BASE_DIR: Path = Path(__file__).resolve().parents[1]

    RAW_DATA_DIR: Path = BASE_DIR / "data" / "raw" / "NASA_CMAPSS"
    INTERIM_DIR: Path = BASE_DIR / "data" / "interim"
    PROCESSED_DIR: Path = BASE_DIR / "data" / "processed"
    MODEL_DIR: Path = BASE_DIR / "models"
    OUTPUT_DIR: Path = BASE_DIR / "outputs"
    UPLOAD_DIR: Path = BASE_DIR / "uploads"

    DATASET_FILE: str = "N-CMAPSS_DS01-005.h5"
    DATASET_ID: str = "DS01_005"
    MAX_ROWS: int = 1_000_000

    RANDOM_STATE: int = 42

    N_CONTEXT_CLUSTERS: int = 4
    KMEANS_N_INIT: int = 10
    KMEANS_MODEL_FILE: str = "kmeans.pkl"

    FEATURE_ENGINEERING_WINDOW: int = 10

    DIGITAL_TWIN_WINDOW_SIZE: int = 50
    DIGITAL_TWIN_MODEL_FILE: str = "best_lstm_twin.keras"
    DIGITAL_TWIN_EPOCHS: int = 8
    DIGITAL_TWIN_BATCH_SIZE: int = 64
    DIGITAL_TWIN_LEARNING_RATE: float = 0.001
    DIGITAL_TWIN_DROPOUT: float = 0.2

    RESIDUAL_ALIGNMENT_WINDOW: int = 50
    RESIDUAL_ANOMALY_PERCENTILE: int = 99

    ISOLATION_FOREST_N_ESTIMATORS: int = 150
    ISOLATION_FOREST_CONTAMINATION: float = 0.02
    ISOLATION_FOREST_N_JOBS: int = -1
    ISOLATION_FOREST_VERBOSE: int = 1
    ISOLATION_FOREST_MODEL_FILE: str = "isolation_forest.pkl"

    LSTM_AE_MAX_ROWS: int = 300_000
    LSTM_AE_WINDOW_SIZE: int = 30
    LSTM_AE_EPOCHS: int = 10
    LSTM_AE_BATCH_SIZE: int = 32
    LSTM_AE_UNITS: int = 64
    LSTM_AE_DROPOUT: float = 0.2
    LSTM_AE_LEARNING_RATE: float = 0.001
    LSTM_AE_VALIDATION_SPLIT: float = 0.2
    LSTM_AE_EARLY_STOPPING_PATIENCE: int = 3
    LSTM_AE_REDUCE_LR_FACTOR: float = 0.5
    LSTM_AE_REDUCE_LR_PATIENCE: int = 2
    LSTM_AE_MIN_LR: float = 1e-6
    LSTM_AE_ANOMALY_PERCENTILE: int = 99
    LSTM_AUTOENCODER_MODEL_FILE: str = "best_lstm_autoencoder.keras"
    LSTM_AUTOENCODER_FULL_MODEL_FILE: str = "lstm_autoencoder.keras"
    LSTM_AUTOENCODER_SCALER_FILE: str = "lstm_autoencoder_scaler.pkl"

    RESIDUAL_FUSION_WEIGHT: float = 0.4
    IFOREST_FUSION_WEIGHT: float = 0.4
    LSTM_AE_FUSION_WEIGHT: float = 0.2

    WARNING_QUANTILE: float = 0.70
    CRITICAL_QUANTILE: float = 0.90
    EARLY_WARNING_QUANTILE: float = 0.90
    EARLY_WARNING_WINDOW: int = 10

    SCALER_FILE: str = "scaler.pkl"

    CORS_ORIGINS: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:5173",
        ]
    )

    W_COLS: List[str] = Field(
        default_factory=lambda: [
            "altitude",
            "mach_number",
            "throttle_resolver_angle",
            "ambient_temperature",
        ]
    )

    XS_COLS: List[str] = Field(
        default_factory=lambda: [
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
            "corrected_core_speed",
        ]
    )

    def create_directories(self) -> None:
        for folder in [
            self.RAW_DATA_DIR,
            self.INTERIM_DIR,
            self.PROCESSED_DIR,
            self.MODEL_DIR,
            self.OUTPUT_DIR,
            self.UPLOAD_DIR,
            self.OUTPUT_DIR / "anomaly",
            self.OUTPUT_DIR / "digital_twin",
            self.OUTPUT_DIR / "explanations",
            self.OUTPUT_DIR / "uncertainty",
            self.OUTPUT_DIR / "reasoning",
            self.OUTPUT_DIR / "feedback",
            self.OUTPUT_DIR / "final",
        ]:
            folder.mkdir(parents=True, exist_ok=True)

    @property
    def dataset_path(self) -> Path:
        return self.RAW_DATA_DIR / self.DATASET_FILE

    @property
    def scaler_path(self) -> Path:
        return self.MODEL_DIR / self.SCALER_FILE

    @property
    def kmeans_model_path(self) -> Path:
        return self.MODEL_DIR / self.KMEANS_MODEL_FILE

    @property
    def digital_twin_model_path(self) -> Path:
        return self.MODEL_DIR / self.DIGITAL_TWIN_MODEL_FILE

    @property
    def isolation_forest_model_path(self) -> Path:
        return self.MODEL_DIR / self.ISOLATION_FOREST_MODEL_FILE

    @property
    def lstm_autoencoder_model_path(self) -> Path:
        return self.MODEL_DIR / self.LSTM_AUTOENCODER_MODEL_FILE

    @property
    def lstm_autoencoder_scaler_path(self) -> Path:
        return self.MODEL_DIR / self.LSTM_AUTOENCODER_SCALER_FILE


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.create_directories()
    return settings


settings = get_settings()

BASE_DIR = settings.BASE_DIR
RAW_DATA_DIR = settings.RAW_DATA_DIR
INTERIM_DIR = settings.INTERIM_DIR
PROCESSED_DIR = settings.PROCESSED_DIR
MODEL_DIR = settings.MODEL_DIR
OUTPUT_DIR = settings.OUTPUT_DIR
UPLOAD_DIR = settings.UPLOAD_DIR

DATASET_FILE = settings.DATASET_FILE
DATASET_ID = settings.DATASET_ID
MAX_ROWS = settings.MAX_ROWS

RANDOM_STATE = settings.RANDOM_STATE
N_CONTEXT_CLUSTERS = settings.N_CONTEXT_CLUSTERS

W_COLS = settings.W_COLS
XS_COLS = settings.XS_COLS