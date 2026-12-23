"""
Universal AI Document Intelligence Platform — Master Preprocessing Service
Coordinates quality analysis, intelligent strategy selection, geometry rectification,
adaptive enhancement, coordinate mapping traceability, candidate generation, and OCR-ready export.
"""

import time
import uuid
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import cv2
import numpy as np

from preprocessing.models import (
    PreprocessingProfile,
    CandidateType,
    ImageColorMode,
    ExportFormat,
    DefectType,
    ImageQualityMetrics,
    TransformationRecord,
    CandidateResult,
    PreprocessedDocumentPage,
)
from preprocessing.coordinate_mapper import CoordinateMapper
from preprocessing.quality_analyzer import AdvancedQualityAnalyzer
from preprocessing.geometry import DocumentGeometryEngine
from preprocessing.adaptive_enhancer import AdaptiveEnhancer
from preprocessing.candidate_generator import CandidateGenerator
from configs.logging_config import logger
from configs.settings import settings


# Maximum safe pixel count to prevent decompression bombs (50 megapixels)
MAX_PIXEL_LIMIT = 50_000_000


class AdvancedPreprocessingService:
    """
    Enterprise-grade Computer Vision Preprocessing Engine.
    Self-evaluating, measurable, coordinate-preserving image enhancement pipeline.
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        target_dpi: int = 300,
        enable_candidate_generation: bool = True,
    ):
        base_processed = getattr(settings, "PROCESSED_STORAGE_DIR", getattr(settings, "PROCESSED_DIR", Path("./storage/processed")))
        self.output_dir = output_dir or (base_processed / "preprocessed")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.target_dpi = target_dpi
        self.enable_candidate_generation = enable_candidate_generation

        self.quality_analyzer = AdvancedQualityAnalyzer()
        self.geometry_engine = DocumentGeometryEngine()
        self.enhancer = AdaptiveEnhancer()
        self.candidate_generator = CandidateGenerator(
            quality_analyzer=self.quality_analyzer,
            enhancer=self.enhancer,
        )

    def preprocess_image(
        self,
        image_input: Union[str, Path, np.ndarray],
        page_number: int = 1,
        document_id: Optional[str] = None,
        profile: Optional[PreprocessingProfile] = None,
        force_color_preservation: bool = False,
        export_format: ExportFormat = ExportFormat.PNG,
    ) -> PreprocessedDocumentPage:
        """
        Execute full adaptive preprocessing pipeline on a document page.
        Guarantees original image immutability and precise coordinate mapping.
        """
        start_time = time.perf_counter()
        doc_id = document_id or f"doc_{uuid.uuid4().hex[:8]}"

        # -------------------------------------------------------------
        # 1. Safe Image Loading & Verification (Immutability Guaranteed)
        # -------------------------------------------------------------
        if isinstance(image_input, (str, Path)):
            orig_path = Path(image_input)
            if not orig_path.exists():
                raise FileNotFoundError(f"Input image not found: {orig_path}")
            # Safe read: original file is never written to or overwritten
            img_bgr = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError(f"Failed to decode image from path: {orig_path}")
            original_ref_path = orig_path
        elif isinstance(image_input, np.ndarray):
            # Create immutable clone of array
            img_bgr = image_input.copy()
            # Save original snapshot into storage if not already from disk
            temp_orig_dir = self.output_dir / doc_id / "original"
            temp_orig_dir.mkdir(parents=True, exist_ok=True)
            original_ref_path = temp_orig_dir / f"page_{page_number}_orig.png"
            cv2.imwrite(str(original_ref_path), img_bgr)
        else:
            raise TypeError("image_input must be a file path or numpy.ndarray")

        # Decompression bomb and size check
        h, w = img_bgr.shape[:2]
        if (h * w) > MAX_PIXEL_LIMIT:
            raise ValueError(f"Image dimensions ({w}x{h}={w*h} px) exceed safe limit of {MAX_PIXEL_LIMIT} px")

        # Initialize Coordinate Mapper on pristine dimensions
        coord_mapper = CoordinateMapper((h, w))
        transform_history: List[TransformationRecord] = []

        # -------------------------------------------------------------
        # 2. Initial Quality Intelligence & Defect Diagnosis
        # -------------------------------------------------------------
        initial_metrics = self.quality_analyzer.analyze(img_bgr)
        current_img = img_bgr.copy()

        # -------------------------------------------------------------
        # 3. Strategy Selection & Profile Determination
        # -------------------------------------------------------------
        if profile is not None:
            active_profile = profile
        elif force_color_preservation:
            active_profile = PreprocessingProfile.COLOR_PRESERVED
        elif initial_metrics.composite_score < 40.0:
            active_profile = PreprocessingProfile.AGGRESSIVE_CLEAN
        else:
            active_profile = PreprocessingProfile.BALANCED_PRINTED

        logger.info(
            "Page %d processing with profile=%s (Initial score: %.1f, Defects: %s)",
            page_number,
            active_profile.value,
            initial_metrics.composite_score,
            [d.value for d in initial_metrics.detected_defects],
        )

        # -------------------------------------------------------------
        # 4. Geometry Normalization: Orientation, Deskew & Borders
        # -------------------------------------------------------------
        # Orientation
        t0 = time.perf_counter()
        current_img, rot_angle = self.geometry_engine.normalize_orientation(current_img, coord_mapper)
        # H-2: Determine orientation metadata for Phase 5 integration contract.
        # Gradient-energy heuristic reliably detects 90° landscape→portrait only.
        # 180° and 270° are symmetric under gradient energy so they cannot be
        # resolved here; Phase 5 OCR must provide authoritative classification.
        if rot_angle == 90:
            _orient_confidence = 0.85
            _orient_requires_ocr = False
        else:
            _orient_confidence = 0.5
            _orient_requires_ocr = True
        _estimated_orientation = rot_angle

        if rot_angle != 0:
            transform_history.append(
                TransformationRecord(
                    step_name=f"orientation_rotate_{rot_angle}deg",
                    input_shape=img_bgr.shape,
                    output_shape=current_img.shape,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    parameters={"rotation_angle": rot_angle},
                )
            )

        # Deskew
        t0 = time.perf_counter()
        shape_before = current_img.shape
        current_img, deskew_angle = self.geometry_engine.deskew(current_img, coord_mapper)
        if abs(deskew_angle) >= 0.5:
            transform_history.append(
                TransformationRecord(
                    step_name=f"deskew_{deskew_angle}deg",
                    input_shape=shape_before,
                    output_shape=current_img.shape,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    parameters={"deskew_angle": deskew_angle},
                )
            )

        # Clean Borders
        if DefectType.HEAVY_BORDER in initial_metrics.detected_defects:
            t0 = time.perf_counter()
            shape_before = current_img.shape
            current_img = self.geometry_engine.clean_borders(current_img, coord_mapper)
            transform_history.append(
                TransformationRecord(
                    step_name="clean_scanner_borders",
                    input_shape=shape_before,
                    output_shape=current_img.shape,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )

        # -------------------------------------------------------------
        # 5. Specialized Adaptive Enhancement
        # -------------------------------------------------------------
        is_color_preserved = (active_profile == PreprocessingProfile.COLOR_PRESERVED)

        if is_color_preserved:
            # Color-aware enhancement in LAB color space
            t0 = time.perf_counter()
            enhanced = self.enhancer.enhance_color_preserved(current_img)
            transform_history.append(
                TransformationRecord(
                    step_name="color_lab_enhancement",
                    input_shape=current_img.shape,
                    output_shape=enhanced.shape,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )
        else:
            # Grayscale / binarized pipeline
            gray = cv2.cvtColor(current_img, cv2.COLOR_BGR2GRAY) if len(current_img.shape) == 3 else current_img

            if active_profile == PreprocessingProfile.HANDWRITING_PRESERVATION:
                t0 = time.perf_counter()
                enhanced = self.enhancer.enhance_handwriting_preservation(gray)
                transform_history.append(
                    TransformationRecord(
                        step_name="handwriting_preservation_enhancement",
                        input_shape=gray.shape,
                        output_shape=enhanced.shape,
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )

            elif active_profile == PreprocessingProfile.AGGRESSIVE_CLEAN:
                t0 = time.perf_counter()
                leveled = self.enhancer.normalize_illumination(gray)
                denoised = self.enhancer.denoise_gaussian(leveled)
                clahe_img = self.enhancer.apply_clahe(denoised, clip_limit=3.0)
                enhanced = self.enhancer.binarize_adaptive(clahe_img)
                transform_history.append(
                    TransformationRecord(
                        step_name="aggressive_clean_pipeline",
                        input_shape=gray.shape,
                        output_shape=enhanced.shape,
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )

            else:  # BALANCED_PRINTED / MINIMAL_FAST
                t0 = time.perf_counter()
                leveled = self.enhancer.normalize_illumination(gray)
                clahe_img = self.enhancer.apply_clahe(leveled, clip_limit=2.2)

                # Sharpen if blurry
                if DefectType.MOTION_BLUR in initial_metrics.detected_defects:
                    clahe_img = self.enhancer.conservative_sharpen(clahe_img, strength=0.4)

                enhanced = clahe_img
                transform_history.append(
                    TransformationRecord(
                        step_name="balanced_printed_enhancement",
                        input_shape=gray.shape,
                        output_shape=enhanced.shape,
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )

        # -------------------------------------------------------------
        # 6. Controlled Resolution Normalization (Target 300 DPI)
        # -------------------------------------------------------------
        curr_h, curr_w = enhanced.shape[:2]
        estimated_cur_dpi = curr_w / 8.27 if curr_w > 1000 else curr_w / 3.37
        if estimated_cur_dpi < 200.0 and (curr_h * curr_w * 4) <= MAX_PIXEL_LIMIT:
            t0 = time.perf_counter()
            scale_factor = min(2.5, self.target_dpi / max(100.0, estimated_cur_dpi))
            new_w = int(round(curr_w * scale_factor))
            new_h = int(round(curr_h * scale_factor))
            enhanced = cv2.resize(enhanced, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            coord_mapper.record_scale(scale_factor, scale_factor)
            transform_history.append(
                TransformationRecord(
                    step_name="dpi_upscale_normalization",
                    input_shape=(curr_h, curr_w),
                    output_shape=enhanced.shape,
                    parameters={"scale_factor": scale_factor, "target_dpi": self.target_dpi},
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )

        # -------------------------------------------------------------
        # 7. Final Quality Measurement & Artifact Persistence
        # -------------------------------------------------------------
        final_metrics = self.quality_analyzer.analyze(enhanced)

        page_output_dir = self.output_dir / doc_id
        page_output_dir.mkdir(parents=True, exist_ok=True)

        ext = export_format.value
        processed_filename = f"page_{page_number}_processed.{ext}"
        processed_path = page_output_dir / processed_filename

        cv2.imwrite(str(processed_path), enhanced)

        # -------------------------------------------------------------
        # 8. Multi-Candidate Generation (for difficult documents or debugging)
        # -------------------------------------------------------------
        candidate_paths: Dict[str, Path] = {}
        if self.enable_candidate_generation and (
            initial_metrics.composite_score < 65.0 or active_profile == PreprocessingProfile.AGGRESSIVE_CLEAN
        ):
            cand_gray = cv2.cvtColor(current_img, cv2.COLOR_BGR2GRAY) if len(current_img.shape) == 3 else current_img
            cand_results = self.candidate_generator.generate_candidates(
                image_gray=cand_gray,
                output_dir=page_output_dir / "candidates",
                page_number=page_number,
                image_bgr=current_img if is_color_preserved else None,
            )
            for c in cand_results:
                candidate_paths[c.candidate_type.value] = c.image_path

        total_latency_ms = (time.perf_counter() - start_time) * 1000.0

        logger.info(
            "Preprocessing complete for page %d: %s -> %s (Final quality: %.1f, Latency: %.1f ms)",
            page_number,
            original_ref_path.name,
            processed_filename,
            final_metrics.composite_score,
            total_latency_ms,
        )

        # Build output page contract with H-2 orientation metadata
        page_result = PreprocessedDocumentPage(
            page_number=page_number,
            original_image_path=original_ref_path,
            processed_image_path=processed_path,
            candidate_images=candidate_paths,
            transformation_history=transform_history,
            initial_quality=initial_metrics,
            final_quality=final_metrics,
            applied_profile=active_profile,
            is_color_preserved=is_color_preserved,
            export_dpi=self.target_dpi,
            coordinate_transform_metadata=coord_mapper.to_dict(),
            processing_latency_ms=round(total_latency_ms, 2),
            # H-2: Orientation metadata for Phase 5 OCR integration
            estimated_orientation=_estimated_orientation,
            orientation_confidence=_orient_confidence,
            orientation_source="geometry_heuristic",
            orientation_requires_ocr_verification=_orient_requires_ocr,
        )

        # M-1: Attach live CoordinateMapper so Phase 5 can call map_bbox_to_original()
        page_result.attach_coordinate_mapper(coord_mapper)

        return page_result
