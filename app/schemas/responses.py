"""
DocuForge AI - API Request & Response Schemas (Pydantic v2)
Strict type definitions for endpoints, validation, and serialization.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class BoundingBoxSchema(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    height: float


class OCRLineSchema(BaseModel):
    text: str
    confidence: float
    bbox: BoundingBoxSchema
    polygon: List[List[float]] = Field(default_factory=list)
    page: int
    line_index: int
    origin: str
    reading_order_idx: int


class TableCellSchema(BaseModel):
    row: int
    col: int
    text: str
    is_header: bool = False


class TableDataSchema(BaseModel):
    page: int
    table_index: int
    bbox: BoundingBoxSchema
    rows: int
    cols: int
    headers: List[str]
    data: List[List[str]]
    confidence: float
    extraction_method: str
    markdown: str


class ExtractedEntitySchema(BaseModel):
    entity_type: str
    value: str
    normalized: str
    confidence: float
    source_text: str
    page: int
    bbox: BoundingBoxSchema
    validation_status: Optional[str] = "valid"
    validation_error: Optional[str] = None


class KeyValueAssociationSchema(BaseModel):
    label_text: str
    value_text: str
    label_bbox: BoundingBoxSchema
    value_bbox: BoundingBoxSchema
    page: int
    confidence: float
    geometric_relation: str


class PageResultSchema(BaseModel):
    page_number: int
    width: float
    height: float
    line_count: int
    avg_confidence: float
    lines: List[OCRLineSchema]
    full_text: str
    reading_order_text: str


class DocumentTriageSchema(BaseModel):
    doc_type: str
    page_count: int
    has_text_layer: bool
    has_raster_images: bool
    has_vector_lines: bool
    character_density: float
    needs_ocr: bool
    confidence: float


class PipelineResponseSchema(BaseModel):
    success: bool = True
    filename: str
    doc_type: str
    page_count: int
    quality_score: float
    processing_time_ms: float
    confidence_distribution: Dict[str, int]
    triage: DocumentTriageSchema
    pages: List[PageResultSchema]
    entities: List[ExtractedEntitySchema]
    tables: List[TableDataSchema]
    key_values: List[KeyValueAssociationSchema]
    universal_markdown: str
    pipeline_steps: List[str]
    warnings: List[str]


class ValidationRequestSchema(BaseModel):
    gstin: Optional[str] = None
    pan: Optional[str] = None
    subtotal: Optional[float] = None
    tax_amount: Optional[float] = None
    total_amount: Optional[float] = None


class ValidationResultSchema(BaseModel):
    is_valid: bool
    field_results: Dict[str, Any]
    mathematical_balance: Optional[Dict[str, Any]] = None


class HealthResponseSchema(BaseModel):
    status: str
    app_name: str
    version: str
    environment: str
    ocr_engine: str
