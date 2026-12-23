"""
DocuForge AI — Universal Document Intelligence Platform
NVIDIA EGM-4B Visual Grounding and Region Localization Domain Models (Phase 2)
==============================================================================
Provides high-fidelity schema definitions for:
- Multi-Prompt Semantic Region Categorization
- Bounding Box Normalization, Pixel Alignment & Geometric Validity
- Per-Region Crop Provenance, Prompt Metadata & Overlay Paths
- Strict Native vs Fallback Telemetry Isolation
- Cross-Page Form & Statutory ID-Proof Reconciliation
"""

from enum import Enum
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field, ConfigDict, model_validator


class EGMRegionType(str, Enum):
    """Categorized visual document regions identified by NVIDIA EGM-4B grounding."""
    PRINTED_TEXT = "printed_text"
    HANDWRITTEN_FIELD = "handwritten_field"
    APPLICANT_NAME = "applicant_name"
    DATE_OF_BIRTH = "date_of_birth"
    ADDRESS = "address"
    MOBILE_NUMBER = "mobile_number"
    IDENTIFICATION_NUMBER = "identification_number"
    APPLICANT_PHOTOGRAPH = "applicant_photograph"
    TABLE = "table"
    CHECKBOX = "checkbox"
    SIGNATURE = "signature"
    STAMP = "stamp"
    UNKNOWN = "unknown"


class EGMBoundingBox(BaseModel):
    """
    Standardized bounding box representation for EGM localized regions.
    Holds both normalized 0-1000 coordinates (Qwen-VL / EGM format) and absolute pixel coordinates.
    Separates geometric validity and confidence from extraction status.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    x1_norm: float = Field(..., ge=0.0, le=1000.0, description="Normalized x1 (0-1000 scale)")
    y1_norm: float = Field(..., ge=0.0, le=1000.0, description="Normalized y1 (0-1000 scale)")
    x2_norm: float = Field(..., ge=0.0, le=1000.0, description="Normalized x2 (0-1000 scale)")
    y2_norm: float = Field(..., ge=0.0, le=1000.0, description="Normalized y2 (0-1000 scale)")

    x1_pixel: int = Field(..., ge=0, description="Absolute pixel x1 in image coordinate space")
    y1_pixel: int = Field(..., ge=0, description="Absolute pixel y1 in image coordinate space")
    x2_pixel: int = Field(..., ge=0, description="Absolute pixel x2 in image coordinate space")
    y2_pixel: int = Field(..., ge=0, description="Absolute pixel y2 in image coordinate space")

    width: int = Field(..., ge=0, description="Region width in pixels")
    height: int = Field(..., ge=0, description="Region height in pixels")

    is_valid: bool = Field(default=True, description="Strict geometric bounds & non-degeneracy check")
    geometry_valid: bool = Field(default=True, description="Explicit geometric validity flag (bounds, area, aspect ratio)")
    localization_confidence: float = Field(default=0.90, ge=0.0, le=1.0, description="Box localization score")
    is_confidence_calibrated: bool = Field(default=False, description="Whether localization_confidence is model-calibrated vs heuristic")
    aspect_ratio: float = Field(default=1.0, description="width / height ratio")
    area_ratio: float = Field(default=0.0, description="box area relative to page area")
    rejection_reason: Optional[str] = Field(default=None, description="Reason if marked invalid")

    # Crop coordinates (preserves physical crop padding separately from the semantic bounding box)
    crop_x1_pixel: Optional[int] = Field(default=None, description="Padded crop x1 in pixel space")
    crop_y1_pixel: Optional[int] = Field(default=None, description="Padded crop y1 in pixel space")
    crop_x2_pixel: Optional[int] = Field(default=None, description="Padded crop x2 in pixel space")
    crop_y2_pixel: Optional[int] = Field(default=None, description="Padded crop y2 in pixel space")
    crop_padding: int = Field(default=0, description="Padding in pixels applied for physical crop extraction")
    original_norm_bbox: Optional[List[float]] = Field(default=None, description="Raw normalized bbox before post-grounding refinement")

    @model_validator(mode="after")
    def _sync_geometry_valid(self) -> "EGMBoundingBox":
        if "geometry_valid" not in self.model_fields_set:
            self.geometry_valid = self.is_valid
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "normalized": [self.x1_norm, self.y1_norm, self.x2_norm, self.y2_norm],
            "pixel": {
                "x1": self.x1_pixel,
                "y1": self.y1_pixel,
                "x2": self.x2_pixel,
                "y2": self.y2_pixel,
                "width": self.width,
                "height": self.height,
            },
            "crop_pixel": {
                "x1": self.crop_x1_pixel if self.crop_x1_pixel is not None else self.x1_pixel,
                "y1": self.crop_y1_pixel if self.crop_y1_pixel is not None else self.y1_pixel,
                "x2": self.crop_x2_pixel if self.crop_x2_pixel is not None else self.x2_pixel,
                "y2": self.crop_y2_pixel if self.crop_y2_pixel is not None else self.y2_pixel,
                "padding": self.crop_padding
            },
            "is_valid": self.is_valid,
            "geometry_valid": self.geometry_valid,
            "localization_confidence": round(self.localization_confidence, 4),
            "is_confidence_calibrated": self.is_confidence_calibrated,
            "aspect_ratio": round(self.aspect_ratio, 2),
            "area_ratio": round(self.area_ratio, 4),
            "rejection_reason": self.rejection_reason,
        }

    def to_xywh_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x1_pixel, self.y1_pixel, self.width, self.height)


class EGMRegion(BaseModel):
    """Visual document region localized by NVIDIA EGM-4B."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    region_id: str = Field(..., description="Unique descriptor (e.g. reg_app_name_01)")
    region_type: EGMRegionType = Field(..., description="Categorized semantic region type")
    field_label: str = Field(..., description="Target field label or prompt descriptor")
    page_number: int = Field(default=1, ge=1, description="1-based page index")
    bbox: EGMBoundingBox = Field(..., description="Normalized and pixel coordinates")
    confidence: float = Field(default=0.90, ge=0.0, le=1.0, description="Model localization confidence")
    prompt: Optional[str] = Field(default=None, description="Specific natural language prompt that localized this region")
    model_provenance: str = Field(default="nvidia/EGM-4B", description="Model identifier provenance")
    raw_model_tokens: Optional[str] = Field(default=None, description="Direct reasoning/grounding token output")
    crop_path: Optional[str] = Field(default=None, description="Filesystem path of persisted image crop")
    target_engine: str = Field(default="rapid_ocr", description="rapid_ocr | htr_engine | table_engine | signature_detector | stamp_detector | omr_detector")


class EGMExtractedField(BaseModel):
    """Final field association result produced by routing EGM crop to downstream engine."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str = Field(..., description="Unique document trace identifier")
    page_number: int = Field(..., ge=1, description="Source page number")
    field_name: str = Field(..., description="Canonical schema field name")
    region_type: str = Field(..., description="EGM semantic region type")
    bbox: Dict[str, Any] = Field(..., description="Bounding box metadata")
    extracted_value: Any = Field(default=None, description="Value extracted by specialized engine")
    extraction_engine: str = Field(..., description="Actual engine that processed the cropped region")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Backward-compatible composite field score")
    localization_score: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Uncalibrated localization plausibility score")
    detection_score: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Visual asset detector score (signature/stamp/photo)")
    ocr_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="OCR/HTR recognition confidence where applicable")
    calibrated_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Calibrated probability only when genuinely calibrated")
    is_confidence_calibrated: bool = Field(default=False, description="True ONLY when calibrated_probability is empirically calibrated")
    geometry_valid: bool = Field(default=True, description="Whether region rectangle geometry is valid")
    semantic_target_valid: Optional[bool] = Field(default=None, description="Whether visual/semantic target evidence matches region_type")
    visual_detection_success: Optional[bool] = Field(default=None, description="Visual detector object-presence confirmation (True/False/None)")
    inference_status: str = Field(default="success", description="success | failed | fallback")
    extraction_status: str = Field(default="extracted", description="extracted | not_detected | needs_review | empty | illegible | failed")
    crop_path: Optional[str] = Field(default=None, description="Path to physical crop file")


class EGMPageTelemetry(BaseModel):
    """
    Per-page NVIDIA EGM-4B inference and localization telemetry.
    Strictly reports exact hardware, loaded weights, native vs fallback mode,
    and memory metrics in full compliance with Phase 2 requirements.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    page_number: int = Field(..., ge=1)
    model_name: str = Field(default="nvidia/EGM-4B")
    checkpoint_loaded: bool = Field(default=False, description="True ONLY when real safetensors weights exist locally")
    is_native_model_loaded: bool = Field(default=False, description="True ONLY when weights are resident in GPU/CPU memory")
    execution_mode: str = Field(
        default="adaptive_visual_grounding_fallback",
        description="native_egm_nf4 | native_egm_4b | adaptive_visual_grounding_fallback | blocked"
    )
    quantization: str = Field(default="none", description="bitsandbytes_nf4 | none")
    device: str = Field(default="cuda:0")
    parameter_count: int = Field(default=4000000000, description="Total parameters of nvidia/EGM-4B (4 Billion)")
    loaded_weight_files: List[str] = Field(default_factory=list, description="List of actual safetensors files resident locally")
    gpu_memory_before_mb: float = Field(default=0.0)
    gpu_memory_after_mb: float = Field(default=0.0)
    cpu_memory_usage_mb: float = Field(default=0.0)
    inference_invoked: bool = Field(default=True)
    inference_status: str = Field(
        default="adaptive_visual_grounding_fallback",
        description="native_inference | adaptive_visual_grounding_fallback | blocked | failed | skipped"
    )
    raw_model_output: Optional[str] = Field(
        default=None,
        description="Raw output tokens directly from model. Never engine name or placeholder string."
    )
    predicted_regions: List[Dict[str, Any]] = Field(default_factory=list)
    crop_generation_status: str = Field(default="all_crops_valid", description="all_crops_valid | partial | failed")
    fallback_reason: Optional[str] = Field(default=None)
    overlay_path: Optional[str] = Field(default=None, description="Annotated visualization overlay path")
    regions_detected_count: int = Field(default=0)
    crops_generated_count: int = Field(default=0)
    ocr_invocations: int = Field(default=0)
    htr_invocations: int = Field(default=0)
    table_invocations: int = Field(default=0)
    signature_invocations: int = Field(default=0)
    stamp_invocations: int = Field(default=0)
    photo_invocations: int = Field(default=0)
    parser_diagnostics: List[Dict[str, Any]] = Field(default_factory=list, description="Structured parser acceptance/rejection records")
    processing_time_ms: float = Field(default=0.0)

    # Backward compatibility aliases
    @property
    def egm_inference_invoked(self) -> bool:
        return self.inference_invoked

    @property
    def egm_inference_status(self) -> str:
        return self.inference_status

    @property
    def safetensors_present(self) -> bool:
        return self.checkpoint_loaded

    @property
    def page_inference_time_ms(self) -> float:
        return self.processing_time_ms


class EGMExecutionResult(BaseModel):
    """
    End-to-End document result of NVIDIA EGM-4B to OCR/HTR visual extraction.
    Integrates multi-prompt grounding, evidence crops, visual overlays,
    and cross-page reconciliation.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str = Field(..., description="Globally unique document trace ID")
    filename: str = Field(..., description="Uploaded document filename")
    pages_processed: int = Field(default=1, ge=1)
    egm_model_name: str = Field(default="nvidia/EGM-4B")
    checkpoint_loaded: bool = Field(default=False)
    is_native_model_loaded: bool = Field(default=False)
    execution_mode: str = Field(default="adaptive_visual_grounding_fallback")
    quantization: str = Field(default="none", description="bitsandbytes_nf4 | none")
    safetensors_present: bool = Field(default=False)
    loaded_weight_files: List[str] = Field(default_factory=list)
    parameter_count: int = Field(default=4000000000)
    fallback_reason: Optional[str] = Field(default=None)
    device: str = Field(default="cuda:0")
    gpu_memory_allocated_mb: float = Field(default=0.0)
    gpu_memory_reserved_mb: float = Field(default=0.0)
    cpu_memory_usage_mb: float = Field(default=0.0)
    total_regions_localized: int = Field(default=0)
    total_crops_generated: int = Field(default=0)
    crop_integrity_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    overlay_paths: List[str] = Field(default_factory=list)
    extracted_fields: List[EGMExtractedField] = Field(default_factory=list)
    structured_record: Dict[str, Any] = Field(default_factory=dict)
    cross_page_reconciliation: Optional[Dict[str, Any]] = Field(default=None)
    page_telemetry: List[EGMPageTelemetry] = Field(default_factory=list)
    total_execution_time_ms: float = Field(default=0.0)
    status: str = Field(default="adaptive_grounding_active", description="native_success | adaptive_grounding_active | blocked | failed")
    inference_status: str = Field(default="adaptive_grounding_active", description="Model inference execution status separate from extraction quality")
    extraction_quality_status: str = Field(default="needs_review", description="complete | partial | needs_review | not_detected (overall extraction quality)")
