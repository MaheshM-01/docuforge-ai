"""
DocuForge AI — Pydantic response schemas.
"""

from pydantic import BaseModel
from typing import List, Optional


class BBox(BaseModel):
    """Bounding box coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float


class OCRLine(BaseModel):
    """Single OCR-detected text line."""
    text: str
    confidence: float
    bbox: BBox
    polygon: List[List[float]]


class OCRPage(BaseModel):
    """OCR results for a single page."""
    page_number: int
    line_count: int
    lines: List[OCRLine]


class OCRResponse(BaseModel):
    """Full OCR response for a document."""
    filename: str
    page_count: int
    total_lines: int
    average_confidence: float
    full_text: str
    pages: List[OCRPage]


class EntityField(BaseModel):
    """Extracted entity field with evidence."""
    field: str
    value: Optional[str] = None
    confidence: float
    page: int
    bbox: BBox
    source_text: str
    status: str  # "validated", "low_confidence", "not_found"
