"""
DocuForge AI - API Subsystem Package
"""

from app.api.ocr import router as ocr_router
from app.api.extract import router as extract_router
from app.api.classify import router as classify_router
from app.api.validate import router as validate_router
from app.api.export import router as export_router

__all__ = [
    "ocr_router",
    "extract_router",
    "classify_router",
    "validate_router",
    "export_router",
]
