"""
Universal AI Document Intelligence Platform — Advanced Preprocessing Test Suite
Tests multi-metric image quality analysis, coordinate mapping traceability,
geometric rectification (deskew, perspective, rotation), adaptive enhancement profiles
(handwriting, color-preserved, balanced), candidate optimization, and original image immutability.
"""

import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import pytest

from preprocessing.models import (
    PreprocessingProfile,
    CandidateType,
    DefectType,
    ExportFormat,
    PreprocessedDocumentPage,
)
from preprocessing.coordinate_mapper import CoordinateMapper
from preprocessing.quality_analyzer import AdvancedQualityAnalyzer
from preprocessing.geometry import DocumentGeometryEngine
from preprocessing.adaptive_enhancer import AdaptiveEnhancer
from preprocessing.candidate_generator import CandidateGenerator
from preprocessing.preprocessor_service import AdvancedPreprocessingService, MAX_PIXEL_LIMIT
from preprocessing.evaluator import PreprocessingEvaluator


@pytest.fixture(scope="module")
def sample_printed_doc() -> np.ndarray:
    """Generate a clean synthetic printed document with lines of text."""
    img = np.full((1000, 800, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Header
    cv2.putText(img, "UNIVERSAL INVOICE # INV-2026-9901", (80, 100), font, 1.0, (20, 20, 20), 2)
    cv2.line(img, (80, 120), (720, 120), (50, 50, 50), 2)
    # Text lines
    for i in range(10):
        y = 180 + i * 50
        cv2.putText(img, f"Line item description for service {i+1} : Taxable value INR 1500.00", (80, y), font, 0.6, (30, 30, 30), 2)
    return img


@pytest.fixture(scope="module")
def sample_color_stamp_doc(sample_printed_doc) -> np.ndarray:
    """Document with red authorized seal and blue signature."""
    img = sample_printed_doc.copy()
    # Add blue handwritten signature
    pts = np.array([[200, 800], [250, 780], [300, 810], [350, 770], [400, 820]], np.int32)
    cv2.polylines(img, [pts], False, (220, 50, 20), 3)  # BGR: blue ink
    # Add purple/violet circular stamp
    cv2.circle(img, (580, 800), 50, (140, 20, 140), 3)
    cv2.putText(img, "APPROVED", (540, 805), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 20, 140), 2)
    return img


class TestCoordinateMapper:
    """Tests for Coordinate Tracking and Reverse Transformation Mapping."""

    def test_point_roundtrip_scaling_and_crop(self):
        mapper = CoordinateMapper((1000, 800))
        # Record crop
        mapper.record_crop(x0=50, y0=50, x1=750, y1=950)
        # Record scale by 2.0
        mapper.record_scale(scale_x=2.0, scale_y=2.0)

        # Test point in transformed space
        # Original (100, 100) -> Crop (50, 50) -> Scale (100, 100)
        mapped_orig = mapper.map_point_to_original(100, 100)
        assert mapped_orig == (100.0, 100.0)

    def test_bbox_mapping(self):
        mapper = CoordinateMapper((1000, 800))
        mapper.record_crop(x0=100, y0=100, x1=500, y1=500)
        # Bbox in cropped space: x=20, y=20, w=100, h=50
        orig_bbox = mapper.map_bbox_to_original((20, 20, 100, 50))
        # Expected in original: x=120, y=120, w=100, h=50
        assert orig_bbox == (120.0, 120.0, 100.0, 50.0)

    def test_rotation_coordinate_inversion(self):
        mapper = CoordinateMapper((800, 800))
        center = (400.0, 400.0)
        # 90 degrees rotation
        mapper.record_rotation(90.0, center, (800, 800))

        # Test forward mapping followed by inverse roundtrip
        forward_pt = mapper.map_point_to_transformed(400.0, 200.0)
        orig_pt = mapper.map_point_to_original(*forward_pt)
        assert abs(orig_pt[0] - 400.0) <= 0.01
        assert abs(orig_pt[1] - 200.0) <= 0.01


class TestQualityAnalyzer:
    """Tests for Advanced Multi-Metric Quality Analysis."""

    def test_blur_metrics_sharp_vs_blurred(self, sample_printed_doc):
        analyzer = AdvancedQualityAnalyzer()
        sharp_metrics = analyzer.analyze(sample_printed_doc)

        # Apply strong Gaussian blur
        blurred = cv2.GaussianBlur(sample_printed_doc, (25, 25), 0)
        blur_metrics = analyzer.analyze(blurred)

        assert sharp_metrics.laplacian_variance > blur_metrics.laplacian_variance
        assert sharp_metrics.tenengrad_sharpness > blur_metrics.tenengrad_sharpness
        assert DefectType.MOTION_BLUR in blur_metrics.detected_defects
        assert sharp_metrics.composite_score > blur_metrics.composite_score

    def test_contrast_and_illumination_metrics(self, sample_printed_doc):
        analyzer = AdvancedQualityAnalyzer()
        # Create low contrast washed-out image
        gray = cv2.cvtColor(sample_printed_doc, cv2.COLOR_BGR2GRAY)
        low_contrast = (gray * 0.2 + 150).astype(np.uint8)
        metrics = analyzer.analyze(low_contrast)

        assert metrics.rms_contrast < 35.0
        assert DefectType.LOW_CONTRAST in metrics.detected_defects

    def test_noise_estimation(self, sample_printed_doc):
        analyzer = AdvancedQualityAnalyzer()
        gray = cv2.cvtColor(sample_printed_doc, cv2.COLOR_BGR2GRAY)

        # Add heavy Gaussian noise
        noise = np.random.normal(0, 30, gray.shape).astype(np.float32)
        noisy = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        metrics = analyzer.analyze(noisy)
        assert metrics.noise_estimate > 10.0
        assert DefectType.GAUSSIAN_NOISE in metrics.detected_defects


class TestDocumentGeometry:
    """Tests for Deskewing, Orientation and Perspective Rectification."""

    def test_deskew_correction(self, sample_printed_doc):
        engine = DocumentGeometryEngine()
        h, w = sample_printed_doc.shape[:2]
        center = (w / 2.0, h / 2.0)

        # Rotate by +5.0 degrees
        rot_mat = cv2.getRotationMatrix2D(center, 5.0, 1.0)
        skewed = cv2.warpAffine(sample_printed_doc, rot_mat, (w, h), borderValue=(255, 255, 255))

        mapper = CoordinateMapper((h, w))
        deskewed, detected_angle = engine.deskew(skewed, coord_mapper=mapper)

        # Should detect angle near 5 degrees and record rotation
        assert abs(abs(detected_angle) - 5.0) <= 1.5
        assert len(mapper.transform_stack) == 1

    def test_scanner_border_cleaning(self, sample_printed_doc):
        engine = DocumentGeometryEngine()
        h, w = sample_printed_doc.shape[:2]
        # Add thick black border around image
        bordered = sample_printed_doc.copy()
        bordered[:40, :] = 0
        bordered[-40:, :] = 0
        bordered[:, :40] = 0
        bordered[:, -40:] = 0

        mapper = CoordinateMapper((h, w))
        cleaned = engine.clean_borders(bordered, coord_mapper=mapper)
        assert cleaned.shape[0] < h or cleaned.shape[1] < w
        assert len(mapper.transform_stack) == 1


class TestAdaptiveEnhancer:
    """Tests for Specialized Enhancement Profiles (Handwriting & Color)."""

    def test_illumination_normalization(self):
        enhancer = AdaptiveEnhancer()
        # Create gradient shadow from top (dark) to bottom (bright)
        h, w = 400, 400
        grad = np.tile(np.linspace(50, 240, h, dtype=np.uint8)[:, np.newaxis], (1, w))
        # Place text in the shadowed region
        cv2.putText(grad, "SHADOWED TEXT", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 10, 2)

        leveled = enhancer.normalize_illumination(grad, kernel_size=51)
        # Background should be normalized towards white
        assert np.mean(leveled[:100, :]) > 180

    def test_handwriting_preservation_mode(self, sample_color_stamp_doc):
        enhancer = AdaptiveEnhancer()
        gray = cv2.cvtColor(sample_color_stamp_doc, cv2.COLOR_BGR2GRAY)
        handwritten_bin = enhancer.enhance_handwriting_preservation(gray)

        # Binarized output should have black text on white background
        assert handwritten_bin.shape == gray.shape
        black_pixel_ratio = np.count_nonzero(handwritten_bin == 0) / float(handwritten_bin.size)
        assert 0.01 <= black_pixel_ratio <= 0.20

    def test_color_preservation_mode(self, sample_color_stamp_doc):
        enhancer = AdaptiveEnhancer()
        enhanced_bgr = enhancer.enhance_color_preserved(sample_color_stamp_doc)

        # Assert output is 3-channel color and not collapsed to grayscale
        assert len(enhanced_bgr.shape) == 3
        assert enhanced_bgr.shape[2] == 3
        # Check that blue signature is still distinctly blue (B > R)
        blue_region = enhanced_bgr[770:820, 200:400]
        # In blue region, mean Blue channel should exceed mean Red channel
        assert np.mean(blue_region[:, :, 0]) > np.mean(blue_region[:, :, 2])


class TestCandidateGenerator:
    """Tests for Multi-Candidate Generation and Phase 5 OCR Feedback Interface."""

    def test_generate_all_candidates(self, sample_color_stamp_doc, tmp_path):
        generator = CandidateGenerator()
        gray = cv2.cvtColor(sample_color_stamp_doc, cv2.COLOR_BGR2GRAY)
        cand_dir = tmp_path / "candidates"

        results = generator.generate_candidates(
            image_gray=gray,
            output_dir=cand_dir,
            page_number=1,
            image_bgr=sample_color_stamp_doc,
        )

        assert len(results) >= 6
        cand_types = {r.candidate_type for r in results}
        assert CandidateType.ORIGINAL_GRAY in cand_types
        assert CandidateType.CLAHE_ENHANCED in cand_types
        assert CandidateType.OTSU_BINARIZED in cand_types
        assert CandidateType.ADAPTIVE_GAUSSIAN in cand_types
        assert CandidateType.COLOR_ENHANCED in cand_types

        # Verify candidate files exist on disk
        for r in results:
            assert r.image_path.exists()
            assert r.quality_metrics.composite_score >= 0.0

    def test_phase5_ocr_feedback_hook(self, sample_printed_doc, tmp_path):
        generator = CandidateGenerator()
        gray = cv2.cvtColor(sample_printed_doc, cv2.COLOR_BGR2GRAY)
        results = generator.generate_candidates(gray, tmp_path / "cands")

        # Simulate Phase 5 OCR feedback giving high confidence to CLAHE_ENHANCED
        mock_ocr_feedback = {
            CandidateType.ORIGINAL_GRAY: {"confidence": 0.72, "cer": 0.15, "char_count": 180},
            CandidateType.CLAHE_ENHANCED: {"confidence": 0.98, "cer": 0.02, "char_count": 210},
            CandidateType.OTSU_BINARIZED: {"confidence": 0.85, "cer": 0.08, "char_count": 195},
        }

        best = generator.select_best_with_ocr_feedback(results, mock_ocr_feedback)
        assert best.candidate_type == CandidateType.CLAHE_ENHANCED
        assert best.phase5_ocr_feedback["confidence"] == 0.98


class TestMasterPreprocessingService:
    """Integration Tests for the Master Preprocessing Service."""

    def test_original_image_immutability(self, sample_printed_doc, tmp_path):
        """Verify original image is completely immutable and not altered on disk."""
        orig_file = tmp_path / "test_orig.png"
        cv2.imwrite(str(orig_file), sample_printed_doc)

        # Hash before processing
        with open(orig_file, "rb") as f:
            hash_before = hashlib.sha256(f.read()).hexdigest()

        service = AdvancedPreprocessingService(output_dir=tmp_path / "out")
        page_res = service.preprocess_image(
            image_input=orig_file,
            page_number=1,
            document_id="doc_immutability_test",
        )

        # Hash after processing
        with open(orig_file, "rb") as f:
            hash_after = hashlib.sha256(f.read()).hexdigest()

        assert hash_before == hash_after
        assert page_res.processed_image_path.exists()
        assert page_res.processed_image_path != orig_file

    def test_large_image_decompression_protection(self, tmp_path):
        """Verify decompression bomb / excessive megapixel protection."""
        service = AdvancedPreprocessingService(output_dir=tmp_path / "out")
        # Fake huge image dimensions exceeding 50 megapixels
        huge_fake_img = np.zeros((10000, 6000, 3), dtype=np.uint8)  # 60 MP > 50 MP

        with pytest.raises(ValueError, match="exceed safe limit"):
            service.preprocess_image(huge_fake_img, page_number=1)

    def test_ocr_export_formats(self, sample_printed_doc, tmp_path):
        """Test exporting OCR-ready image in JPEG and TIFF formats."""
        service = AdvancedPreprocessingService(output_dir=tmp_path / "out")

        res_jpeg = service.preprocess_image(
            sample_printed_doc,
            page_number=1,
            export_format=ExportFormat.JPEG,
        )
        assert res_jpeg.processed_image_path.suffix.lower() in [".jpg", ".jpeg"]
        assert res_jpeg.processed_image_path.exists()

        res_tiff = service.preprocess_image(
            sample_printed_doc,
            page_number=2,
            export_format=ExportFormat.TIFF,
        )
        assert res_tiff.processed_image_path.suffix.lower() == ".tiff"
        assert res_tiff.processed_image_path.exists()

    def test_visual_evaluator_exports(self, sample_color_stamp_doc, tmp_path):
        """Test generation of visual side-by-side comparison and audit JSON."""
        service = AdvancedPreprocessingService(output_dir=tmp_path / "out")
        page_res = service.preprocess_image(
            sample_color_stamp_doc,
            page_number=1,
            profile=PreprocessingProfile.COLOR_PRESERVED,
        )

        comp_path = PreprocessingEvaluator.generate_side_by_side_comparison(page_res)
        assert comp_path.exists()
        assert comp_path.stat().st_size > 1000

        json_path = PreprocessingEvaluator.export_quality_audit_json(page_res)
        assert json_path.exists()
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            assert data["page_number"] == 1
            assert data["applied_profile"] == "color_preserved"
            assert "quality_gain" in data
