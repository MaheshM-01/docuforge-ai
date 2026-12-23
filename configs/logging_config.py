"""
Universal AI Document Intelligence Platform — Enterprise Logging Configuration
Provides structured console logging and rotating file logs with correlation tracking.
"""

import sys
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from configs.settings import settings


def setup_application_logging() -> logging.Logger:
    """Configures centralized root logging with rotating file handler and colored console output."""
    settings.init_storage_directories()
    log_dir = settings.LOGS_DIR
    log_file = log_dir / "platform.log"

    root_logger = logging.getLogger()
    numeric_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    root_logger.setLevel(numeric_level)

    formatter = logging.Formatter(settings.LOG_FORMAT)

    # Check if a RotatingFileHandler is already registered
    has_file_handler = any(isinstance(h, RotatingFileHandler) for h in root_logger.handlers)
    if not has_file_handler:
        file_handler = RotatingFileHandler(
            filename=str(log_file),
            maxBytes=settings.LOG_FILE_MAX_BYTES,
            backupCount=settings.LOG_FILE_BACKUP_COUNT,
            encoding="utf-8"
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    has_stream_handler = any(isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler) for h in root_logger.handlers)
    if not has_stream_handler:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    logger = logging.getLogger("DocuForge")
    logger.info(f"Initialized application logging (Level: {settings.LOG_LEVEL}, Path: {log_file})")
    return logger


# Global logger instance
logger = setup_application_logging()
