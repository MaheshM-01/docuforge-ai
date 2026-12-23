"""
DocuForge AI - Global Configuration Engine
Manages environment variables, pipeline thresholds, and runtime options with Pydantic v2.
"""

from pathlib import Path
from typing import List, Union
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application Metadata
    APP_NAME: str = "DocuForge AI"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = Field(default="production", description="development | staging | production")
    APP_DEBUG: bool = Field(default=False, description="Application debug flag")

    @field_validator("APP_DEBUG", mode="before")
    @classmethod
    def parse_debug(cls, v: Union[str, bool, None]) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() in ("true", "1", "yes", "on", "debug")
        return False

    LOG_LEVEL: str = "INFO"

    # Server Options
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: List[str] = Field(
        default_factory=list,
        description="Explicit allowed cross-origin URLs in production; localhost dev origins auto-enabled outside production.",
    )

    # Storage & Workspace Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    UPLOAD_DIR: Path = BASE_DIR / "data" / "uploads"
    SAMPLES_DIR: Path = BASE_DIR / "data" / "samples"
    MAX_UPLOAD_SIZE_MB: int = 35
    MAX_PDF_PAGES: int = 50
    MAX_IMAGE_PIXELS: int = 40_000_000

    # OCR Subsystem Options
    OCR_ENGINE_TYPE: str = Field(default="rapidocr", description="rapidocr | paddleocr | tesseract")
    OCR_LANG: str = "en"
    OCR_USE_GPU: bool = False
    OCR_USE_ANGLE_CLS: bool = True
    OCR_DET_DB_THRESH: float = 0.30
    OCR_DET_DB_BOX_THRESH: float = 0.50
    OCR_REC_BATCH_NUM: int = 16
    OCR_MAX_TEXT_LENGTH: int = 120

    # Image Preprocessing Thresholds
    PREPROCESS_TARGET_DPI: int = 300
    DESKEW_MAX_ANGLE: float = 45.0
    DESKEW_MIN_ANGLE: float = 0.50
    CLAHE_CLIP_LIMIT: float = 2.0
    CLAHE_GRID_SIZE: int = 8

    # NLP & Extraction Thresholds
    CONFIDENCE_HIGH_THRESHOLD: float = 0.90
    CONFIDENCE_MED_THRESHOLD: float = 0.70
    DEDUPLICATION_SIMILARITY_THRESHOLD: float = 0.85
    DEDUPLICATION_IOU_THRESHOLD: float = 0.50

    # Spatial Raycasting for Key-Value Pairing
    KV_MAX_HORIZONTAL_DISTANCE: float = 400.0
    KV_MAX_VERTICAL_DISTANCE: float = 120.0
    KV_LINE_HEIGHT_TOLERANCE: float = 15.0

    def init_directories(self) -> None:
        """Ensure necessary runtime directories exist on startup."""
        self.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


settings = AppSettings()
