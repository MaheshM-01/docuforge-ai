"""
Universal AI Document Intelligence Platform — Environment & Configuration Test Suite
Verifies Pydantic v2 settings loading, directory creation, structured logging, and modular package imports.
"""

import sys
from pathlib import Path
import pytest

# Ensure workspace root is in path
workspace_dir = Path(__file__).resolve().parent.parent
if str(workspace_dir) not in sys.path:
    sys.path.insert(0, str(workspace_dir))

from configs.settings import settings, ApplicationSettings
from configs.logging_config import logger


def test_settings_initialization():
    """Verifies that ApplicationSettings loads valid default configuration."""
    assert settings.PROJECT_NAME == "Universal AI Document Intelligence Platform"
    assert settings.PROJECT_VERSION == "3.0.0"
    assert settings.PORT == 8000
    assert settings.MAX_UPLOAD_SIZE_MB == 50
    assert settings.BLUR_LAPLACIAN_THRESHOLD == 100.0


def test_runtime_directories_creation():
    """Verifies that all storage, logs, and evidence directories are created properly."""
    settings.init_storage_directories()
    assert settings.STORAGE_DIR.exists()
    assert settings.UPLOAD_DIR.exists()
    assert settings.PROCESSED_DIR.exists()
    assert settings.EVIDENCE_DIR.exists()
    assert settings.EXPORT_DIR.exists()
    assert settings.LOGS_DIR.exists()


def test_logging_subsystem():
    """Verifies that the structured logger operates without error and writes to log file."""
    assert logger is not None
    logger.info("Executing Phase 1 environment test suite verification.")
    log_file = settings.LOGS_DIR / "platform.log"
    assert log_file.exists()
    assert log_file.stat().st_size > 0


def test_modular_package_imports():
    """Verifies that all required Phase 1 domain packages are cleanly importable."""
    packages = [
        "configs",
        "backend",
        "core",
        "document_ingestion",
        "classification",
        "preprocessing",
        "ocr",
        "handwriting",
        "computer_vision",
        "extraction",
        "nlp",
        "validation",
        "decision_engine",
        "rag",
        "database",
        "api",
        "authentication",
        "monitoring"
    ]
    for pkg in packages:
        __import__(pkg)
