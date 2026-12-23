"""
Universal AI Document Intelligence Platform — Document Ingestion Subsystem
Exports domain models, quality gate evaluator, PDF processor, and master ingestion gateway.
"""

from document_ingestion.models import (
    SupportedFormat,
    IngestionStatus,
    QualityVerdict,
    ImageQualityAssessment,
    DocumentMetadata,
    IngestedPage,
    IngestionResult,
)
from document_ingestion.quality_gate import QualityGateEngine
from document_ingestion.pdf_processor import PDFProcessor
from document_ingestion.ingestion_service import DocumentIngestionService

__all__ = [
    "SupportedFormat",
    "IngestionStatus",
    "QualityVerdict",
    "ImageQualityAssessment",
    "DocumentMetadata",
    "IngestedPage",
    "IngestionResult",
    "QualityGateEngine",
    "PDFProcessor",
    "DocumentIngestionService",
]
