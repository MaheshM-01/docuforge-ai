"""
Universal AI Document Intelligence Platform — Global Configuration Engine
Manages all runtime options, storage paths, model toggles, security keys, and DPDP settings via Pydantic v2.
"""

from pathlib import Path
from typing import List, Union, Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ApplicationSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # 1. Project Metadata
    PROJECT_NAME: str = "Universal AI Document Intelligence Platform"
    PROJECT_VERSION: str = "3.0.0"
    ENVIRONMENT: str = Field(default="development", description="development | staging | production")
    DEBUG: bool = Field(default=False, description="Debug mode flag")

    @field_validator("DEBUG", mode="before")
    @classmethod
    def parse_debug_flag(cls, v: Union[str, bool, None]) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() in ("true", "1", "yes", "on", "debug")
        return False

    # 2. Server & Network Options
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 4
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8501",  # Streamlit default
        "http://localhost:5173",  # Vite React
        "http://127.0.0.1:8000",
        "*"
    ]

    # 3. Base Paths & Storage Subsystems
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    STORAGE_DIR: Path = BASE_DIR / "storage"
    UPLOAD_DIR: Path = BASE_DIR / "storage" / "uploads"
    PROCESSED_DIR: Path = BASE_DIR / "storage" / "processed"
    PROCESSED_STORAGE_DIR: Path = BASE_DIR / "storage" / "processed"
    EVIDENCE_DIR: Path = BASE_DIR / "storage" / "evidence"
    EXPORT_DIR: Path = BASE_DIR / "storage" / "exports"
    LOGS_DIR: Path = BASE_DIR / "logs"
    MAX_UPLOAD_SIZE_MB: int = 50

    # 4. Database & Caching Configurations
    DATABASE_URL: str = Field(
        default="sqlite+aiosqlite:///./storage/docuforge.db",
        description="Async PostgreSQL or SQLite connection URI"
    )
    SYNC_DATABASE_URL: str = Field(
        default="sqlite:///./storage/docuforge.db",
        description="Sync PostgreSQL or SQLite connection URI for migrations/Celery"
    )
    REDIS_URL: str = "redis://localhost:6379/0"
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION_NAME: str = "document_intelligence_chunks"

    # 5. Security, Authentication & DPDP Compliance
    SECRET_KEY: str = "docuforge-universal-platform-secret-key-change-in-production-2026"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440  # 24 hours
    ENABLE_PII_MASKING: bool = True
    MASK_AADHAAR: bool = True
    MASK_PAN: bool = False
    DATA_RETENTION_DAYS: int = 90  # Automated retention policy

    # 6. Quality Gate & Preprocessing Thresholds
    BLUR_LAPLACIAN_THRESHOLD: float = 100.0
    BLUR_RETRY_THRESHOLD: float = 50.0
    MIN_RESOLUTION_DPI: int = 150
    TARGET_PREPROCESS_DPI: int = 300
    AUTO_DESKEW_MAX_ANGLE: float = 45.0

    # 7. Hybrid Extraction Engine & Model Options
    PRIMARY_OCR_ENGINE: str = Field(default="rapidocr", description="rapidocr | paddleocr | mock")
    OCR_LANG: str = "en"
    OCR_USE_GPU: bool = Field(default=True, description="Enable CUDA GPU hardware acceleration when available")
    OCR_DEVICE: str = Field(default="auto", description="Device target: auto | cuda | cpu")
    OCR_GPU_ID: int = Field(default=0, description="Target GPU device index")
    ENABLE_HANDWRITING_RECOGNITION: bool = True
    HANDWRITING_MODEL_NAME: str = "microsoft/trocr-base-handwritten"
    ENABLE_VLM: bool = False  # Feature-flagged local Vision-Language Model
    VLM_MODEL_NAME: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    VLM_DEVICE: str = "cuda" if OCR_USE_GPU else "cpu"
    VLM_TEMPERATURE: float = 0.0

    # 8. Decision Engine & Risk Confidence Thresholds
    CONFIDENCE_DOCUMENT_AUTO_APPROVE: float = 0.85
    CONFIDENCE_CRITICAL_FIELD_MIN: float = 0.90
    ENABLE_MANDATORY_REVALIDATION: bool = True

    # 9. Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    LOG_FILE_MAX_BYTES: int = 10 * 1024 * 1024  # 10 MB
    LOG_FILE_BACKUP_COUNT: int = 5

    def init_storage_directories(self) -> None:
        """Creates all required runtime storage, evidence, and log directories."""
        for d in [
            self.STORAGE_DIR,
            self.UPLOAD_DIR,
            self.PROCESSED_DIR,
            self.EVIDENCE_DIR,
            self.EXPORT_DIR,
            self.LOGS_DIR
        ]:
            d.mkdir(parents=True, exist_ok=True)


settings = ApplicationSettings()
settings.init_storage_directories()
