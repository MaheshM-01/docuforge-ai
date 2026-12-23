"""
Universal AI Document Intelligence Platform — OCR Domain Models
Pydantic v2 domain schemas for OCR words, lines, blocks, requests, results,
orientation hypotheses, processing metadata, and audit records.
"""

from enum import Enum
from pathlib import Path
from typing import List, Tuple, Optional, Any, Dict
from datetime import datetime, timezone
from pydantic import BaseModel, Field, ConfigDict, field_validator


class ConfidenceStatus(str, Enum):
    CALIBRATED = "calibrated"                      # Statistically calibrated model probability (0.0..1.0)
    UNCALIBRATED_DIGITAL = "uncalibrated_digital"  # Born-digital vector glyph text (no neural probability)
    ESTIMATED = "estimated"                        # Heuristic or aggregated composite estimation
    FALLBACK = "fallback"                          # Default or degraded fallback value


class ExtractionMethod(str, Enum):
    BORN_DIGITAL = "born_digital"                  # Zero-OCR PyMuPDF vector glyph parser
    MOCK_OCR = "mock_ocr"                          # Deterministic simulation for CI/CD test fixtures
    PADDLEOCR = "paddleocr"                        # PaddleOCR / PP-OCRv4 engine
    RAPIDOCR = "rapidocr"                          # RapidOCR ONNX Runtime engine
    ONNX_DBNET = "onnx_dbnet"                      # ONNX Runtime DBNet text detector + CRNN recognizer
    FALLBACK = "fallback"                          # Graceful fallback recovery path


class EngineStatus(str, Enum):
    REAL_OCR = "REAL_OCR"                          # Active genuine neural OCR inference
    MOCK_FALLBACK = "MOCK_FALLBACK"                # Simulated mock fallback engaged
    OCR_UNAVAILABLE = "OCR_UNAVAILABLE"            # OCR engine disabled or unserviceable


class ReadingOrder(str, Enum):
    NATURAL = "natural"                            # Top-to-bottom, left-to-right
    COLUMNAR = "columnar"                          # Multi-column magazine / newspaper flow
    LAYOUT_BLOCK = "layout_block"                  # Bounding block reading order


class OCRWord(BaseModel):
    """Atomic recognized word token with dual bounding boxes and font metadata."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    text: str = Field(..., description="Recognized word text string")
    confidence: Optional[float] = Field(
        default=None,
        description="Calibrated confidence score (0.0..1.0) or None for born-digital vector text",
    )
    confidence_status: ConfidenceStatus = Field(
        default=ConfidenceStatus.CALIBRATED,
        description="Confidence provenance category",
    )
    bbox_processed: Tuple[float, float, float, float] = Field(
        ...,
        description="(x, y, w, h) in 300 DPI preprocessed image pixel coordinates",
    )
    bbox_original: Tuple[float, float, float, float] = Field(
        ...,
        description="(x, y, w, h) in pristine original document pixel coordinates",
    )
    font_name: Optional[str] = Field(default=None, description="Font family name if born-digital")
    font_size: Optional[float] = Field(default=None, description="Font size in points if born-digital")
    font_flags: Optional[int] = Field(default=None, description="Font styling bitflags (bold, italic)")
    is_handwritten: bool = Field(default=False, description="Whether token is classified as handwriting")

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: Optional[float]) -> Optional[float]:
        if v is not None:
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Confidence score {v} must be between 0.0 and 1.0")
            return round(v, 4)
        return None

    @field_validator("bbox_processed", "bbox_original")
    @classmethod
    def validate_bbox(cls, v: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        if len(v) != 4:
            raise ValueError(f"Bounding box must be a 4-tuple (x, y, w, h), got {v}")
        x, y, w, h = v
        if w < 0 or h < 0:
            raise ValueError(f"Width ({w}) and height ({h}) of bounding box cannot be negative")
        return (round(float(x), 2), round(float(y), 2), round(float(w), 2), round(float(h), 2))


class OCRLine(BaseModel):
    """Reconstructed text line composed of ordered word tokens."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    line_number: int = Field(..., ge=1, description="1-based line sequence number")
    text: str = Field(..., description="Full synthesized text string for this line")
    confidence: Optional[float] = Field(
        default=None,
        description="Average or calibrated confidence for line tokens, or None for digital text",
    )
    confidence_status: ConfidenceStatus = Field(default=ConfidenceStatus.CALIBRATED)
    words: List[OCRWord] = Field(default_factory=list, description="Ordered word tokens")
    bbox_processed: Tuple[float, float, float, float] = Field(
        ...,
        description="(x, y, w, h) in processed image pixel space",
    )
    bbox_original: Tuple[float, float, float, float] = Field(
        ...,
        description="(x, y, w, h) in original document pixel space",
    )
    reading_order_index: int = Field(default=0, description="Global page reading order position")
    font_size_pt: Optional[float] = Field(default=None, description="Font point size (pt)")
    font_height_px: Optional[float] = Field(default=None, description="Physical letter bounding box height in pixels")
    font_size_category: Optional[str] = Field(default=None, description="Category: fine_print, body_text, subheading, heading")

    def compute_font_metrics(self, dpi: int = 150) -> Dict[str, Any]:
        """Calculates precise font/letter size metrics from the bounding box height."""
        h_px = round(float(self.bbox_processed[3]), 2)
        if self.font_size_pt is not None:
            pt = round(float(self.font_size_pt), 1)
        else:
            pt = round(h_px * (72.0 / float(dpi)), 1)
            self.font_size_pt = pt

        self.font_height_px = h_px

        if pt <= 8.5:
            cat = "fine_print"
        elif pt <= 13.5:
            cat = "body_text"
        elif pt <= 18.5:
            cat = "subheading"
        else:
            cat = "heading"

        self.font_size_category = cat
        return {
            "font_size_pt": pt,
            "font_height_px": h_px,
            "category": cat
        }

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: Optional[float]) -> Optional[float]:
        if v is not None:
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Confidence score {v} must be between 0.0 and 1.0")
            return round(v, 4)
        return None


class OCRBlock(BaseModel):
    """Paragraph, column, or structural text block."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    block_number: int = Field(..., ge=1, description="1-based block index")
    text: str = Field(..., description="Consolidated block text")
    lines: List[OCRLine] = Field(default_factory=list, description="Constituent text lines")
    bbox_processed: Tuple[float, float, float, float]
    bbox_original: Tuple[float, float, float, float]
    block_type: str = Field(default="text", description="Block category: text | header | table | caption")


class OrientationHypothesis(BaseModel):
    """Evaluation hypothesis for page orientation (0, 90, 180, 270 degrees)."""
    angle: int = Field(..., description="Orientation angle in degrees: 0, 90, 180, or 270")
    score: float = Field(..., ge=0.0, le=1.0, description="Confidence score for this hypothesis (0..1)")
    reason: str = Field(..., description="Diagnostic justification for score")


class OrientationResolutionResult(BaseModel):
    """Authoritative orientation decision produced by the OCR orientation resolver."""
    resolved_angle: int = Field(
        ...,
        description="Authoritative page orientation in degrees (0, 90, 180, 270)",
    )
    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Calibrated or estimated confidence (0..1)",
    )
    confidence_status: ConfidenceStatus = Field(default=ConfidenceStatus.ESTIMATED)
    hypotheses: List[OrientationHypothesis] = Field(
        default_factory=list,
        description="Evaluated alternative hypotheses across all four angles",
    )
    is_ambiguous: bool = Field(
        default=False,
        description="True if top hypotheses have close scores (< margin threshold)",
    )
    verification_complete: bool = Field(
        default=True,
        description="True if OCR evidence was sufficient to verify orientation",
    )
    source: str = Field(default="ocr_resolver", description="Module producing this decision")


class OCRProcessingMetadata(BaseModel):
    """Audit metadata recorded during OCR extraction."""
    engine_name: str = Field(..., description="Identifier of the executing engine")
    engine_version: Optional[str] = Field(default=None, description="Engine release version")
    extraction_method: ExtractionMethod = Field(..., description="Strategy utilized")
    is_mock: bool = Field(default=False, description="Flag indicating mock/simulated engine")
    engine_status: EngineStatus = Field(default=EngineStatus.REAL_OCR, description="Status: REAL_OCR | MOCK_FALLBACK | OCR_UNAVAILABLE")
    degraded_reason: Optional[str] = Field(default=None, description="Reason if degraded or mock fallback")
    latency_ms: float = Field(..., ge=0.0, description="Total execution time in milliseconds")
    language: Optional[str] = Field(default="en", description="Target ISO language code")
    device: str = Field(default="cpu", description="Execution hardware: cpu | cuda | mps")
    execution_provider: Optional[str] = Field(default=None, description="Active ONNX provider: CUDAExecutionProvider | CPUExecutionProvider")
    gpu_device_name: Optional[str] = Field(default=None, description="GPU device model name if available")


class OCRFailure(BaseModel):
    """Structured error descriptor for degraded or failed page extraction."""
    page_number: int = Field(..., ge=1)
    error_type: str = Field(..., description="Error classification string")
    message: str = Field(..., description="Human-readable exception details")
    engine_attempted: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class OCRAuditRecord(BaseModel):
    """Lightweight audit log record for regulatory monitoring and throughput telemetry."""
    document_id: Optional[str] = None
    page_number: int = Field(..., ge=1)
    engine_used: str
    extraction_method: ExtractionMethod
    total_words: int = 0
    total_lines: int = 0
    mean_confidence: Optional[float] = None
    latency_ms: float
    success: bool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class OCRCandidateResult(BaseModel):
    """Generated OCR candidate token or phrase with confidence and spatial box."""
    candidate_id: str
    text: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: Tuple[float, float, float, float]


class OCRPageResult(BaseModel):
    """Comprehensive output contract for a single page after Phase 5B processing."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    page_number: int = Field(..., ge=1, description="1-based page index")
    raw_text: str = Field(default="", description="Full plain text document transcription")
    words: List[OCRWord] = Field(default_factory=list, description="Extracted word tokens")
    lines: List[OCRLine] = Field(default_factory=list, description="Extracted text lines")
    low_confidence_lines: List[OCRLine] = Field(
        default_factory=list,
        description="Detections below confidence cutoff preserved for diagnostic telemetry and review",
    )
    blocks: List[OCRBlock] = Field(default_factory=list, description="Extracted reading blocks")
    mean_confidence: Optional[float] = Field(
        default=None,
        description="Average word confidence or None if digital vector text",
    )
    confidence_status: ConfidenceStatus = Field(default=ConfidenceStatus.CALIBRATED)
    orientation: OrientationResolutionResult = Field(
        ...,
        description="Authoritative page orientation decision",
    )
    metadata: OCRProcessingMetadata = Field(..., description="Engine execution metadata")
    engine_status: EngineStatus = Field(default=EngineStatus.REAL_OCR, description="Status: REAL_OCR | MOCK_FALLBACK | OCR_UNAVAILABLE")
    degraded_reason: Optional[str] = Field(default=None, description="Reason if degraded or mock fallback")
    device: Optional[str] = Field(default=None, description="Active execution device: cpu | cuda")
    execution_provider: Optional[str] = Field(default=None, description="Active ONNX execution provider")
    gpu_device_name: Optional[str] = Field(default=None, description="GPU device model name if available")
    audit: Optional[OCRAuditRecord] = None
    error: Optional[OCRFailure] = None
    is_digital_pdf: bool = Field(
        default=False,
        description="True if extracted via native born-digital PyMuPDF path",
    )


class OCRRequest(BaseModel):
    """Input parameters passed to an OCR engine."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    page_number: int = Field(default=1, ge=1)
    image_path: Optional[Path] = None
    pdf_path: Optional[Path] = None
    language: str = Field(default="en", description="Primary recognition language")
    target_dpi: int = Field(default=300, description="Normalized rendering DPI")
    force_engine: Optional[str] = None
    timeout_seconds: float = Field(default=30.0, ge=1.0)
