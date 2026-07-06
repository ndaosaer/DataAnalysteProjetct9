from pydantic_settings import BaseSettings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

class Settings(BaseSettings):
    APP_NAME: str = "Segmentation Client API"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "API de segmentation client par clustering ML — Projet 9 · Data Analyst Portfolio"
    )
    DEBUG: bool = True

    SCALER_PATH: Path = BASE_DIR / "scaler.pkl"
    MODEL_PATH: Path  = BASE_DIR / "clustering_model.pkl"
    META_PATH: Path   = BASE_DIR / "model_metadata.json"
    DATA_PATH: Path   = BASE_DIR / "customers_segmented.csv"

    CORS_ORIGINS: list = ["*"]

    class Config:
        case_sensitive = True

settings = Settings()
