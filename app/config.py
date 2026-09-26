"""
DocuForge AI — Application configuration.
"""

from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # App
    APP_NAME: str = "DocuForge AI"
    DEBUG: bool = True
    API_VERSION: str = "v1"

    # Database
    DATABASE_URL: str = "postgresql://docuforge:docuforge@localhost:5432/docuforge_db"

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"

    # CORS
    ALLOWED_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:8000"]

    # OCR
    OCR_LANG: str = "en"
    OCR_USE_ANGLE_CLS: bool = True
    OCR_USE_GPU: bool = False

    # Confidence threshold for human review
    CONFIDENCE_THRESHOLD: float = 0.80

    # File upload
    MAX_UPLOAD_SIZE_MB: int = 50
    UPLOAD_DIR: str = "uploads"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
