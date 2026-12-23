"""
Universal AI Document Intelligence Platform — Advanced Computer Vision Preprocessing Models
Pydantic v2 domain schemas for image quality metrics, transformation traceability,
coordinate mapping, candidate generation, and OCR-ready contracts.
"""

from enum import Enum
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from datetime import datetime, timezone
from pydantic import BaseModel, Field, ConfigDict, PrivateAttr


class PreprocessingProfile(str, Enum):
    BALANCED_PRINTED = "balanced_printed"              # Standard printed documents (invoices, forms)
    HANDWRITING_PRESERVATION = "handwriting_preservation"  # Delicate strokes, signatures, handwritten forms
    COLOR_PRESERVED = "color_preserved"                # Preserves stamps, colored logos, security marks
    AGGRESSIVE_CLEAN = "aggressive_clean"              # High-noise, dark shadow, heavily degraded scans
    MINIMAL_FAST = "minimal_fast"                      # High quality inputs needing only deskew/normalization


class CandidateType(str, Enum):
    ORIGINAL_GRAY = "original_gray"
    CLAHE_ENHANCED = "clahe_enhanced"
    OTSU_BINARIZED = "otsu_binarized"
    ADAPTIVE_GAUSSIAN = "adaptive_gaussian"
    DENOISED_CLAHE = "denoised_clahe"
    SHARPENED_ADAPTIVE = "sharpened_adaptive"
    COLOR_ENHANCED = "color_enhanced"


class ImageColorMode(str, Enum):
    COLOR_BGR = "bgr"
    COLOR_RGB = "rgb"
    GRAYSCALE = "grayscale"
    BINARIZED = "binarized"


class ExportFormat(str, Enum):
    PNG = "png"
    JPEG = "jpg"
    TIFF = "tiff"


class DefectType(str, Enum):
    MOTION_BLUR = "motion_blur"
    LOW_CONTRAST = "low_contrast"
    UNEVEN_ILLUMINATION = "uneven_illumination"
    SALT_PEPPER_NOISE = "salt_pepper_noise"
    GAUSSIAN_NOISE = "gaussian_noise"
    SKEW = "skew"
    PERSPECTIVE_DISTORTION = "perspective_distortion"
    FADED_TEXT = "faded_text"
    LOW_RESOLUTION = "low_resolution"
    DARK_SHADOWS = "dark_shadows"
    HEAVY_BORDER = "heavy_border"


class ImageQualityMetrics(BaseModel):
    """Multi-metric composite image quality assessment."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    laplacian_variance: float = Field(..., description="Blur metric: variance of Laplacian")
    tenengrad_sharpness: float = Field(..., description="Tenengrad gradient sharpness score")
    rms_contrast: float = Field(..., description="Root Mean Square global contrast")
    local_contrast: float = Field(..., description="Patch-based local contrast variance")
    mean_brightness: float = Field(..., description="Average luminance (0..255)")
    shadow_clipping_pct: float = Field(..., description="Percentage of deeply shadowed pixels (< 15)")
    highlight_clipping_pct: float = Field(..., description="Percentage of overexposed pixels (> 240)")
    noise_estimate: float = Field(..., description="Estimated high-frequency noise level")
    text_visibility_score: float = Field(..., description="Estimated edge-to-background contrast ratio")
    edge_density: float = Field(..., description="Ratio of Canny edge pixels to total pixels")
    estimated_dpi: int = Field(..., description="Estimated image DPI based on standard dimensions")
    border_noise_ratio: float = Field(..., description="Fraction of black/dark border pixels around perimeter")
    composite_score: float = Field(..., ge=0.0, le=100.0, description="Weighted composite quality index (0..100)")
    detected_defects: List[DefectType] = Field(default_factory=list, description="List of diagnosed visual defects")


class TransformationRecord(BaseModel):
    """Audit log of a single transformation applied to an image."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    step_name: str = Field(..., description="Identifier of the operation (e.g. deskew, clahe, denoise)")
    input_shape: Tuple[int, ...] = Field(..., description="(Height, Width) or (Height, Width, Channels)")
    output_shape: Tuple[int, ...] = Field(..., description="Resulting image dimensions")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Execution parameters used")
    duration_ms: float = Field(..., description="Execution time in milliseconds")
    metrics_before: Optional[Dict[str, float]] = None
    metrics_after: Optional[Dict[str, float]] = None
    success: bool = Field(default=True, description="Whether operation succeeded without error")
    error_message: Optional[str] = None


class CandidateResult(BaseModel):
    """A generated candidate image variant with evaluation metrics."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    candidate_type: CandidateType = Field(..., description="Candidate strategy identifier")
    image_path: Path = Field(..., description="File path where candidate image is saved")
    quality_metrics: ImageQualityMetrics = Field(..., description="Measured quality metrics")
    ocr_suitability_score: float = Field(..., description="Calculated suitability score for OCR (0..100)")
    phase5_ocr_feedback: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Slot for Phase 5 OCR confidence/CER feedback evaluation"
    )


class PreprocessedDocumentPage(BaseModel):
    """Standardized output contract for an enhanced document page (ready for Phase 5)."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    page_number: int = Field(..., description="1-based page index")
    original_image_path: Path = Field(..., description="Path to pristine, unmodified original image")
    processed_image_path: Path = Field(..., description="Path to primary selected OCR-ready image")
    candidate_images: Dict[str, Path] = Field(
        default_factory=dict,
        description="Map of candidate name -> file path for multi-candidate evaluation"
    )
    transformation_history: List[TransformationRecord] = Field(
        default_factory=list,
        description="Ordered sequence of transformations applied"
    )
    initial_quality: ImageQualityMetrics = Field(..., description="Quality metrics prior to enhancement")
    final_quality: ImageQualityMetrics = Field(..., description="Quality metrics after enhancement")
    applied_profile: PreprocessingProfile = Field(..., description="Profile utilized for processing")
    is_color_preserved: bool = Field(default=False, description="True if color channels were preserved")
    export_dpi: int = Field(default=300, description="DPI of the exported OCR-ready image")
    coordinate_transform_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Serialized transformation matrices for mapping OCR boxes back to original"
    )
    processing_latency_ms: float = Field(default=0.0, description="Total preprocessing time in ms")
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp of preprocessing execution"
    )

    # ------------------------------------------------------------------
    # H-2: Orientation metadata contract for Phase 5 OCR integration.
    # ------------------------------------------------------------------
    estimated_orientation: int = Field(
        default=0,
        description=(
            "Estimated page rotation in degrees (0, 90, 180, 270). "
            "0 = upright as captured."
        ),
    )
    orientation_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence in orientation estimate (0.0..1.0).",
    )
    orientation_source: str = Field(
        default="geometry_heuristic",
        description=(
            "Source of orientation estimate: 'geometry_heuristic' or 'ocr_classifier'."
        ),
    )
    orientation_requires_ocr_verification: bool = Field(
        default=True,
        description=(
            "True when 180° or 270° ambiguity cannot be resolved from gradient energy alone. "
            "Phase 5 OCR must provide authoritative classification for these cases."
        ),
    )

    # ------------------------------------------------------------------
    # M-1: Private CoordinateMapper attachment for bbox back-projection.
    # ------------------------------------------------------------------
    _coord_mapper: Optional[Any] = PrivateAttr(default=None)

    def attach_coordinate_mapper(self, mapper: Any) -> None:
        """
        Attach a live CoordinateMapper instance so that map_bbox_to_original()
        can project Phase 5 OCR bounding boxes back to original image coordinates.
        Call this in the preprocessing service before returning the result.
        """
        self._coord_mapper = mapper

    def map_bbox_to_original(
        self,
        bbox: Tuple[float, float, float, float],
        clamp: bool = True,
    ) -> Tuple[float, float, float, float]:
        """
        Maps an OCR bounding box (x, y, w, h) in *processed-image* pixel
        coordinates back to *original-image* pixel coordinates by traversing
        the full recorded transformation stack in reverse.

        Args:
            bbox: (x, y, w, h) in the processed / OCR-ready image space.
            clamp: If True (default), clamp result within pristine original dimensions.

        Returns:
            (x, y, w, h) in the pristine original image space.

        Raises:
            RuntimeError: If attach_coordinate_mapper() was not called.
        """
        if self._coord_mapper is None:
            raise RuntimeError(
                "CoordinateMapper is not attached. "
                "Call attach_coordinate_mapper(mapper) on this object before "
                "invoking map_bbox_to_original()."
            )
        return self._coord_mapper.map_bbox_to_original(bbox, clamp=clamp)
