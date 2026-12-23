"""
Universal AI Document Intelligence Platform — Configs Package
Exports central settings and logging configurations.
"""

from configs.settings import settings, ApplicationSettings
from configs.logging_config import logger, setup_application_logging

__all__ = ["settings", "ApplicationSettings", "logger", "setup_application_logging"]
