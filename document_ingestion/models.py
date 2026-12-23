"""
Universal AI Document Intelligence Platform — Ingestion Domain Models
Defines Pydantic v2 schemas for file validation, metadata, quality scoring, and ingestion results.
"""

from enum import Enum
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
from pydantic import BaseModel, Field, ConfigDict


class SupportedFormat(str, Enum):
    PDF = "pdf"
    JPG = "jpg"
    JPEG = "jpeg"
    PNG = "png"
    BMP = "bmp"
    TIFF = "tiff"
    TIF = "tif"


class IngestionStatus(str, Enum):
    RECEIVED = "received"
    PROCESSED = "processed"
    DUPLICATE = "duplicate"
    CORRUPTED = "corrupted"
    UNSUPPORTED = "unsupported"
    QUALITY_FAILED = "quality_failed"
    REJECTED = "rejected"


class QualityVerdict(str, Enum):
    PROCEED = "proceed"                             # Sharp, clear document
    AUTO_ENHANCE_RETRY = "auto_enhance_retry"       # Moderate blur or low contrast, recoverable
    REQUEST_REUPLOAD = "request_reupload"           # Severely blurred, unreadable, unrecoverable
    ESCALATE_MANUAL_REVIEW = "escalate_manual_review"  # Edge-case with partial legible regions


class ImageQualityAssessment(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    laplacian_variance: float = Field(..., description="Variance of Laplacian (blur metric)")
    is_blurry: bool = Field(..., description="True if blur variance < threshold")
    contrast_score: float = Field(..., description="Root Mean Square contrast metric (0..100)")
    brightness_score: float = Field(..., description="Average luminance metric (0..255)")
    resolution_dpi: int = Field(..., description="Calculated or estimated image DPI")
    width_pixels: int = Field(..., description="Image width in pixels")
    height_pixels: int = Field(..., description="Image height in pixels")
    composite_quality_score: float = Field(..., description="Normalized composite quality (0..100)")
    verdict: QualityVerdict = Field(..., description="Decision from quality gate")
    diagnostics: List[str] = Field(default_factory=list, description="Quality findings and warnings")


class DocumentMetadata(BaseModel):
    sha256_hash: str = Field(..., description="SHA-256 cryptographic fingerprint of raw file")
    file_size_bytes: int = Field(..., description="Raw file size in bytes")
    mime_type: str = Field(..., description="Detected MIME content type")
    detected_format: SupportedFormat = Field(..., description="Standardized format extension")
    page_count: int = Field(default=1, description="Number of pages contained in document")
    has_vector_text: bool = Field(default=False, description="True if PDF contains native vector text")
    is_duplicate: bool = Field(default=False, description="True if identical SHA-256 already recorded")
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="UTC ingestion timestamp")
    pdf_title: Optional[str] = None
    pdf_author: Optional[str] = None


class IngestedPage(BaseModel):
    page_number: int = Field(..., description="1-based page index")
    image_path: Path = Field(..., description="Saved high-resolution page image file path")
    thumbnail_path: Optional[Path] = Field(None, description="Low-resolution thumbnail path")
    quality_assessment: ImageQualityAssessment = Field(..., description="Page-level quality audit")
    has_vector_text: bool = Field(default=False, description="Whether page had digital text stream")
    char_count: int = Field(default=0, description="Count of vector characters if available")


class IngestionResult(BaseModel):
    document_id: str = Field(..., description="Unique UUID assigned to document")
    original_filename: str = Field(..., description="Source filename uploaded by user")
    sanitized_filename: str = Field(..., description="Secure sanitized filename")
    status: IngestionStatus = Field(..., description="Overall ingestion state")
    metadata: DocumentMetadata = Field(..., description="Document technical attributes")
    pages: List[IngestedPage] = Field(default_factory=list, description="List of processed page assets")
    overall_quality_verdict: QualityVerdict = Field(..., description="Consolidated quality decision")
    rejection_reason: Optional[str] = None
    processing_latency_ms: float = Field(default=0.0, description="Total ingestion runtime in ms")
