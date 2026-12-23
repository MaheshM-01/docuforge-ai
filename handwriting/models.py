"""
DocuForge AI — Universal Document Intelligence Platform
Handwriting Recognition & Signature Intelligence Domain Models (Phase 14)
"""

from enum import Enum
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timezone
from pydantic import BaseModel, Field, ConfigDict


class HandwritingType(str, Enum):
    COMB_BOX = "comb_box"          # Boxed grid character cells (e.g. Aadhaar, PAN, CAF form boxes)
    FREEFORM = "freeform"          # Cursive or semi-printed freehand lines and words
    SIGNATURE = "signature"        # Applicant, retailer, or witness signature strokes
    PRINTED = "printed"            # Machine-printed standard typography
    UNKNOWN = "unknown"


class StrokeQuality(str, Enum):
    CLEAR = "clear"                # High ink density, continuous stroke, high contrast
    FAINT = "faint"                # Light pressure, faded ink or scan degradation
    BLURRED = "blurred"            # Optical motion blur or low-resolution scan
    BROKEN = "broken"              # Fragmented lines, gaps in characters
    ILLEGIBLE = "illegible"        # Indecipherable strokes or heavy occlusion


class TextZoneType(str, Enum):
    PRINTED = "printed"
    HANDWRITTEN = "handwritten"
    SIGNATURE = "signature"
    STAMP_OR_SEAL = "stamp_or_seal"
    UNKNOWN = "unknown"


class TextZone(BaseModel):
    """Segmented region classified by visual stroke characteristics."""
    zone_id: str = Field(..., description="Unique descriptor for the text region")
    zone_type: TextZoneType = Field(..., description="PRINTED | HANDWRITTEN | SIGNATURE | STAMP_OR_SEAL")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Classification confidence")
    bbox: Dict[str, float] = Field(..., description="x1, y1, x2, y2 coordinates")
    stroke_variance: float = Field(default=0.0, description="Measured stroke width variance")
    ink_density: float = Field(default=0.0, description="Normalized pixel ink ratio")


class HandwrittenCharacterCell(BaseModel):
    """Recognized single character from an isolated comb-box cell."""
    cell_index: int = Field(..., ge=0)
    character: Optional[str] = Field(default=None, description="Recognized character or None if empty")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    is_empty: bool = Field(default=False)
    stroke_quality: StrokeQuality = Field(default=StrokeQuality.CLEAR)
    bbox: Dict[str, float] = Field(default_factory=dict)
    crop_path: Optional[str] = None


class HandwrittenFieldResult(BaseModel):
    """Extraction outcome for a handwritten field (comb-box or freeform)."""
    field_name: str = Field(..., description="Field identifier (e.g. customer_name, mobile_number)")
    recognized_text: Optional[str] = Field(default=None, description="Transcribed string or None if illegible")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Composite field confidence")
    is_handwritten: bool = Field(default=True)
    handwriting_type: HandwritingType = Field(default=HandwritingType.FREEFORM)
    stroke_quality: StrokeQuality = Field(default=StrokeQuality.CLEAR)
    cell_confidences: List[float] = Field(default_factory=list)
    bbox: Dict[str, float] = Field(default_factory=dict)
    crop_path: Optional[str] = None
    is_legible: bool = Field(default=True)
    validation_status: str = Field(default="valid")
    error_message: Optional[str] = None
    fallback_candidates: List[Dict[str, Any]] = Field(default_factory=list)


class SignatureResult(BaseModel):
    """Detection and verification outcome for an endorsement/signature region."""
    signature_id: str = Field(..., description="Unique descriptor (e.g. subscriber_signature, retailer_stamp_signature)")
    detected: bool = Field(..., description="True if a genuine handwritten signature stroke pattern is present")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    status: str = Field(default="not_detected", description="extracted | not_detected | needs_review")
    is_confidence_calibrated: bool = Field(default=False)
    rejection_reason: Optional[str] = Field(default=None)
    bbox: Dict[str, float] = Field(default_factory=dict)
    crop_path: Optional[str] = None
    nearby_label: Optional[str] = None
    aspect_ratio: float = Field(default=1.0)
    stroke_density: float = Field(default=0.0)
    is_verified: bool = Field(default=False)


class HandwritingTelemetry(BaseModel):
    """Document-level handwriting recognition telemetry."""
    handwritten_pages_detected: List[int] = Field(default_factory=list)
    comb_box_fields_extracted: int = Field(default=0)
    freeform_fields_extracted: int = Field(default=0)
    signatures_detected: int = Field(default=0)
    average_htr_confidence: float = Field(default=0.0)
    illegible_fields_count: int = Field(default=0)
    qwen_roi_fallback: List[Dict[str, Any]] = Field(default_factory=list)
