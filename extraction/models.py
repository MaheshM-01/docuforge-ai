"""
Universal AI Document Intelligence Platform — Structural Layout & Visual Evidence Models
Pydantic v2 schemas for table structures, comb-box segmented fields, OMR checkboxes,
visual evidence items (stamps, signatures, photos), and master page extraction results.

Coordinate Convention:
All bounding boxes in this module strictly follow the 4-tuple convention:
    (x, y, width, height)
where x, y are the top-left corner coordinates, and width, height are positive spatial dimensions.
Every entity preserves both:
    bbox_processed: (x, y, w, h) in 300 DPI preprocessed image space
    bbox_original:  (x, y, w, h) in pristine original document image space
"""

from enum import Enum
from pathlib import Path
from typing import List, Tuple, Optional, Any, Dict
from datetime import datetime, timezone
from pydantic import BaseModel, Field, ConfigDict, field_validator

from ocr.models import ConfidenceStatus, OCRPageResult


class CheckboxState(str, Enum):
    CHECKED = "checked"
    UNCHECKED = "unchecked"
    AMBIGUOUS = "ambiguous"


class CheckboxShape(str, Enum):
    SQUARE = "square"
    CIRCULAR = "circular"


class EvidenceType(str, Enum):
    STAMP = "stamp"
    SEAL = "seal"
    SIGNATURE = "signature"
    PHOTO = "photo"
    BARCODE = "barcode"
    COLORED_MARK = "colored_mark"


class VLMProvider(str, Enum):
    DISABLED = "disabled"
    MOCK = "mock"
    LOCAL_QWEN = "local_qwen"
    EXTERNAL_API = "external_api"


def _validate_bbox_tuple(v: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    if len(v) != 4:
        raise ValueError(f"Bounding box must be a 4-tuple (x, y, w, h), got {v}")
    x, y, w, h = v
    if w < 0 or h < 0:
        raise ValueError(f"Width ({w}) and height ({h}) of bounding box cannot be negative")
    return (round(float(x), 2), round(float(y), 2), round(float(w), 2), round(float(h), 2))


class TableCell(BaseModel):
    """Individual cell in an extracted table grid."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    row_idx: int = Field(..., ge=0, description="0-based row index")
    col_idx: int = Field(..., ge=0, description="0-based column index")
    row_span: int = Field(default=1, ge=1, description="Row span for merged cells")
    col_span: int = Field(default=1, ge=1, description="Column span for merged cells")
    text: str = Field(default="", description="Consolidated cell text string")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_status: ConfidenceStatus = Field(default=ConfidenceStatus.CALIBRATED)
    bbox_processed: Tuple[float, float, float, float] = Field(..., description="(x, y, w, h)")
    bbox_original: Tuple[float, float, float, float] = Field(..., description="(x, y, w, h)")
    ocr_word_count: int = Field(default=0, description="Number of OCR tokens associated with cell")

    @field_validator("bbox_processed", "bbox_original")
    @classmethod
    def validate_bbox(cls, v: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        return _validate_bbox_tuple(v)


class ExtractedTable(BaseModel):
    """Structured tabular grid extracted from document page."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    table_index: int = Field(..., ge=1, description="1-based table index on page")
    num_rows: int = Field(..., ge=1, description="Total row count")
    num_cols: int = Field(..., ge=1, description="Total column count")
    is_lattice: bool = Field(..., description="True if lattice/bordered, False if borderless")
    cells: List[TableCell] = Field(default_factory=list, description="All grid cells")
    headers: List[str] = Field(default_factory=list, description="Detected column header titles")
    dataframe_dict: Optional[Dict[str, List[Any]]] = Field(
        default=None,
        description="Tabular dictionary representation for pandas serialization",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    bbox_processed: Tuple[float, float, float, float]
    bbox_original: Tuple[float, float, float, float]

    @field_validator("bbox_processed", "bbox_original")
    @classmethod
    def validate_bbox(cls, v: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        return _validate_bbox_tuple(v)


class CombCell(BaseModel):
    """Single character cell in a boxed numeric or code field."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    cell_index: int = Field(..., ge=0, description="0-based cell position left-to-right")
    char_crop_path: Optional[Path] = Field(default=None, description="Path to isolated cell image crop")
    character: Optional[str] = Field(default=None, description="Recognized character if OCR was available")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    is_empty: bool = Field(default=False, description="True if cell has near-zero ink density")
    fill_density: float = Field(default=0.0, ge=0.0, le=1.0)
    bbox_processed: Tuple[float, float, float, float]
    bbox_original: Tuple[float, float, float, float]

    @field_validator("bbox_processed", "bbox_original")
    @classmethod
    def validate_bbox(cls, v: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        return _validate_bbox_tuple(v)


class ExtractedCombField(BaseModel):
    """Segmented comb-box field (e.g. Aadhaar 12-box, PAN 10-box, phone, pincode)."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    field_id: str = Field(..., description="Identifier for this comb box group")
    cell_count: int = Field(..., ge=1, description="Number of segmented cells")
    cells: List[CombCell] = Field(default_factory=list, description="Ordered character cells")
    segmented_string: Optional[str] = Field(default=None, description="Combined text string if characters available")
    is_broken_border: bool = Field(default=False, description="Flag indicating fragmented or degraded comb lines")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    bbox_processed: Tuple[float, float, float, float]
    bbox_original: Tuple[float, float, float, float]

    @field_validator("bbox_processed", "bbox_original")
    @classmethod
    def validate_bbox(cls, v: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        return _validate_bbox_tuple(v)


class ExtractedCheckbox(BaseModel):
    """OMR mark: checkbox, radio button, or survey option."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    checkbox_id: str = Field(..., description="Unique checkbox identifier on page")
    shape: CheckboxShape = Field(default=CheckboxShape.SQUARE)
    state: CheckboxState = Field(..., description="CHECKED | UNCHECKED | AMBIGUOUS")
    fill_density: float = Field(..., ge=0.0, le=1.0, description="Ink ratio inside inner bounding box")
    shape_confidence: float = Field(..., ge=0.0, le=1.0, description="Geometric contour conformity score")
    mark_confidence: float = Field(..., ge=0.0, le=1.0, description="State classification confidence")
    nearby_label: Optional[str] = Field(default=None, description="Nearby associated OCR text label")
    bbox_processed: Tuple[float, float, float, float]
    bbox_original: Tuple[float, float, float, float]

    @field_validator("bbox_processed", "bbox_original")
    @classmethod
    def validate_bbox(cls, v: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        return _validate_bbox_tuple(v)


class VisualEvidenceItem(BaseModel):
    """Candidate visual region proposal: stamp, seal, signature candidate, photo region."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    evidence_id: str = Field(..., description="Unique evidence descriptor")
    evidence_type: EvidenceType = Field(..., description="STAMP | SEAL | SIGNATURE | PHOTO | BARCODE")
    crop_path: Optional[Path] = Field(default=None, description="Path where cropped evidence image is stored")
    color_family: Optional[str] = Field(default=None, description="Ink color: blue | red | purple | violet | mixed")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Proposal confidence score")
    is_candidate_proposal: bool = Field(default=True, description="Candidate proposal (not verified identity)")
    nearby_label: Optional[str] = Field(default=None, description="Nearby text anchor (e.g. Signature of Subscriber)")
    bbox_processed: Tuple[float, float, float, float]
    bbox_original: Tuple[float, float, float, float]

    @field_validator("bbox_processed", "bbox_original")
    @classmethod
    def validate_bbox(cls, v: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        return _validate_bbox_tuple(v)


class VLMStructuredResponse(BaseModel):
    """Output contract for optional Multimodal Vision-Language Model inference."""
    provider: VLMProvider = Field(default=VLMProvider.DISABLED)
    is_mock: bool = Field(default=False)
    raw_response: str = Field(default="")
    extracted_fields: Dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = Field(default=0.0, ge=0.0)
    error: Optional[str] = None


class StructuredPageExtractionResult(BaseModel):
    """Master consolidated output contract for Phase 5C."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    page_number: int = Field(..., ge=1, description="1-based page index")
    ocr_result: OCRPageResult = Field(..., description="Base OCR tokens, lines, blocks and orientation")
    tables: List[ExtractedTable] = Field(default_factory=list, description="Lattice and borderless tables")
    comb_fields: List[ExtractedCombField] = Field(default_factory=list, description="Segmented comb-box fields")
    checkboxes: List[ExtractedCheckbox] = Field(default_factory=list, description="Detected checkboxes and OMR states")
    visual_evidence: List[VisualEvidenceItem] = Field(default_factory=list, description="Stamps, signatures, photo regions")
    vlm_data: Optional[VLMStructuredResponse] = None
    processing_latency_ms: float = Field(default=0.0, ge=0.0)
    detector_errors: Dict[str, str] = Field(
        default_factory=dict,
        description="Dictionary of non-fatal detector errors for resilience reporting",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
