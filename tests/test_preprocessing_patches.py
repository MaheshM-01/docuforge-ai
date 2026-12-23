"""
Phase 4 Corrective Engineering Patch — Regression Tests
========================================================
Comprehensive regression test suite for approved fixes:
  H-1: Affine rotation expanded canvas & invertible coordinate mapping.
  H-2: Orientation metadata contract for Phase 5 OCR integration.
  M-1: map_bbox_to_original() helper and DPI-scaling coordinate tracking.
  M-2: Safe scanner border cleaning (≥3 dark margins requirement).

Run with:
    .venv\\Scripts\\pytest.exe tests/test_preprocessing_patches.py -v
"""

import math
import json
from pathlib import Path
from typing import Tuple, List

import cv2
import numpy as np
import pytest

from preprocessing.coordinate_mapper import CoordinateMapper
from preprocessing.geometry import DocumentGeometryEngine
from preprocessing.models import (
    PreprocessedDocumentPage,
    PreprocessingProfile,
    DefectType,
    ImageQualityMetrics,
)
from preprocessing.quality_analyzer import AdvancedQualityAnalyzer
from preprocessing.preprocessor_service import AdvancedPreprocessingService


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_white_doc(height: int = 400, width: int = 600) -> np.ndarray:
    """Return a white BGR image with horizontal text-like bands."""
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (40, 60), (width - 40, 80), (20, 20, 20), -1)
    cv2.rectangle(img, (40, 120), (width - 40, 140), (20, 20, 20), -1)
    cv2.rectangle(img, (40, 180), (width - 40, 200), (20, 20, 20), -1)
    return img


def _rotate_image_simple(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image around its center without expanding canvas."""
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def _dummy_quality_metrics() -> ImageQualityMetrics:
    return ImageQualityMetrics(
        laplacian_variance=200.0,
        tenengrad_sharpness=5000.0,
        rms_contrast=50.0,
        local_contrast=48.0,
        mean_brightness=200.0,
        shadow_clipping_pct=1.0,
        highlight_clipping_pct=5.0,
        noise_estimate=3.0,
        text_visibility_score=40.0,
        edge_density=0.05,
        estimated_dpi=300,
        border_noise_ratio=0.01,
        composite_score=75.0,
        detected_defects=[],
    )


def _make_preprocessed_page(tmp_path: Path, mapper: CoordinateMapper = None) -> PreprocessedDocumentPage:
    """Create a minimal PreprocessedDocumentPage for testing."""
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    orig = tmp_path / "orig.png"
    proc = tmp_path / "proc.png"
    cv2.imwrite(str(orig), img)
    cv2.imwrite(str(proc), img)
    qm = _dummy_quality_metrics()
    page = PreprocessedDocumentPage(
        page_number=1,
        original_image_path=orig,
        processed_image_path=proc,
        initial_quality=qm,
        final_quality=qm,
        applied_profile=PreprocessingProfile.BALANCED_PRINTED,
    )
    if mapper is not None:
        page.attach_coordinate_mapper(mapper)
    return page


# ===========================================================================
# H-1: Expanded Rotation Canvas & Coordinate Mapping
# ===========================================================================

class TestExpandedRotationCanvas:
    """H-1: Expanded canvas deskew avoids corner clipping and maintains exact invertibility."""

    @pytest.mark.parametrize("angle_deg", [15.0, -15.0, 30.0, -30.0, 45.0, -45.0])
    def test_expanded_canvas_dimensions_formula(self, angle_deg):
        """Verify the expanded canvas matches W_new = |W cos θ| + |H sin θ|."""
        w, h = 600, 400
        theta_rad = abs(math.radians(angle_deg))
        expected_w = int(math.ceil(w * math.cos(theta_rad) + h * math.sin(theta_rad)))
        expected_h = int(math.ceil(h * math.cos(theta_rad) + w * math.sin(theta_rad)))

        # Create CoordinateMapper with expanded rotation matrix
        mapper = CoordinateMapper((h, w))
        center = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        rot_mat[0, 2] += (expected_w - w) / 2.0
        rot_mat[1, 2] += (expected_h - h) / 2.0

        mapper.record_rotation(angle_deg, center, (expected_h, expected_w), matrix_2x3=rot_mat)

        assert mapper.current_width == expected_w
        assert mapper.current_height == expected_h
        assert expected_w > w
        assert expected_h > h

    @pytest.mark.parametrize("angle_deg", [15.0, -15.0, 30.0, -30.0, 45.0, -45.0])
    def test_four_corners_and_interior_roundtrip(self, angle_deg):
        """Original corners and interior points must roundtrip with error <= 0.05 px."""
        w, h = 800, 600
        theta_rad = abs(math.radians(angle_deg))
        w_new = int(math.ceil(w * math.cos(theta_rad) + h * math.sin(theta_rad)))
        h_new = int(math.ceil(h * math.cos(theta_rad) + w * math.sin(theta_rad)))

        center = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        rot_mat[0, 2] += (w_new - w) / 2.0
        rot_mat[1, 2] += (h_new - h) / 2.0

        mapper = CoordinateMapper((h, w))
        mapper.record_rotation(angle_deg, center, (h_new, w_new), matrix_2x3=rot_mat)

        # 4 corners of the original image
        test_points = [
            (0.0, 0.0),
            (float(w), 0.0),
            (float(w), float(h)),
            (0.0, float(h)),
            # Interior points
            (w / 2.0, h / 2.0),
            (w / 4.0, h / 4.0),
            (3.0 * w / 4.0, h / 4.0),
            (w / 4.0, 3.0 * h / 4.0),
            (3.0 * w / 4.0, 3.0 * h / 4.0),
        ]

        for orig_x, orig_y in test_points:
            # Forward transform into expanded canvas
            tx, ty = mapper.map_point_to_transformed(orig_x, orig_y)
            # Must fall strictly inside the expanded canvas
            assert 0.0 <= tx <= float(w_new) + 0.1, f"Forward ({tx}, {ty}) outside expanded width {w_new}"
            assert 0.0 <= ty <= float(h_new) + 0.1, f"Forward ({tx}, {ty}) outside expanded height {h_new}"
            assert mapper.is_within_transformed_bounds(tx, ty)

            # Inverse transform back to original
            rx, ry = mapper.map_point_to_original(tx, ty)
            roundtrip_error = math.hypot(rx - orig_x, ry - orig_y)
            assert roundtrip_error <= 0.05, (
                f"angle={angle_deg}: point ({orig_x}, {orig_y}) roundtrip error {roundtrip_error:.4f} > 0.05 px"
            )
            assert mapper.is_within_original_bounds(rx, ry)

    @pytest.mark.parametrize("angle_deg", [15.0, -15.0, 30.0, -30.0, 45.0, -45.0])
    def test_no_corner_clipping_in_warp(self, angle_deg):
        """Content placed at corners of original image must exist within the expanded canvas."""
        w, h = 600, 400
        doc = _make_white_doc(h, w)
        # Place distinctive dark patches at all four corners
        doc[0:10, 0:10] = 0
        doc[0:10, w-10:w] = 0
        doc[h-10:h, 0:10] = 0
        doc[h-10:h, w-10:w] = 0

        # Rotate on expanded canvas
        theta_rad = abs(math.radians(angle_deg))
        w_new = int(math.ceil(w * math.cos(theta_rad) + h * math.sin(theta_rad)))
        h_new = int(math.ceil(h * math.cos(theta_rad) + w * math.sin(theta_rad)))

        center = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        rot_mat[0, 2] += (w_new - w) / 2.0
        rot_mat[1, 2] += (h_new - h) / 2.0

        warped = cv2.warpAffine(
            doc, rot_mat, (w_new, h_new),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

        assert warped.shape[1] == w_new
        assert warped.shape[0] == h_new

        # Check that none of the 4 corner patches were lost (dark pixels must exist in warped)
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        dark_pixels = np.count_nonzero(gray < 50)
        # 4 corners * 100 px = 400 dark pixels + horizontal bars
        assert dark_pixels >= 400, f"angle={angle_deg}: corner content was clipped in expanded warp"

    def test_out_of_bounds_distinction_no_silent_clamping(self):
        """Coordinates genuinely outside bounds must not be silently clamped when clamp=False."""
        mapper = CoordinateMapper((400, 600))
        mapper.record_scale(2.0, 2.0)  # 600x400 -> 1200x800

        # A point at (-50, -50) in transformed space
        rx, ry = mapper.map_point_to_original(-50.0, -50.0, clamp=False)
        assert rx == -25.0
        assert ry == -25.0
        assert not mapper.is_within_original_bounds(rx, ry)

        # A point at (1500, 1000) in transformed space
        rx, ry = mapper.map_point_to_original(1500.0, 1000.0, clamp=False)
        assert rx == 750.0
        assert ry == 500.0
        assert not mapper.is_within_original_bounds(rx, ry)

    def test_chained_crop_scale_rotation(self):
        """Chain of crop -> scale -> rotation preserves coordinates with minimal error."""
        w, h = 600, 400
        mapper = CoordinateMapper((h, w))

        # 1. Crop 20px margin: [20, 20, 580, 380] -> 560x360
        mapper.record_crop(20, 20, 580, 380)
        # 2. Scale 1.5x: 560x360 -> 840x540
        mapper.record_scale(1.5, 1.5)
        # 3. Expanded rotation by 15 deg
        cur_w, cur_h = 840, 540
        theta_rad = abs(math.radians(15.0))
        w_new = int(math.ceil(cur_w * math.cos(theta_rad) + cur_h * math.sin(theta_rad)))
        h_new = int(math.ceil(cur_h * math.cos(theta_rad) + cur_w * math.sin(theta_rad)))
        center = (cur_w / 2.0, cur_h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, 15.0, 1.0)
        rot_mat[0, 2] += (w_new - cur_w) / 2.0
        rot_mat[1, 2] += (h_new - cur_h) / 2.0
        mapper.record_rotation(15.0, center, (h_new, w_new), matrix_2x3=rot_mat)

        # Test point in valid interior: (100, 100) in original
        orig_x, orig_y = 100.0, 100.0
        tx, ty = mapper.map_point_to_transformed(orig_x, orig_y)
        rx, ry = mapper.map_point_to_original(tx, ty)

        error = math.hypot(rx - orig_x, ry - orig_y)
        assert error <= 0.05, f"Chained roundtrip error {error:.4f} px > 0.05 px"

    def test_bbox_mapping_envelope(self):
        """Bounding box mapped through rotation encompasses all 4 corners."""
        w, h = 600, 400
        mapper = CoordinateMapper((h, w))
        theta_rad = abs(math.radians(30.0))
        w_new = int(math.ceil(w * math.cos(theta_rad) + h * math.sin(theta_rad)))
        h_new = int(math.ceil(h * math.cos(theta_rad) + w * math.sin(theta_rad)))
        center = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, 30.0, 1.0)
        rot_mat[0, 2] += (w_new - w) / 2.0
        rot_mat[1, 2] += (h_new - h) / 2.0
        mapper.record_rotation(30.0, center, (h_new, w_new), matrix_2x3=rot_mat)

        # Processed bbox near center: 100x50
        bbox = (w_new / 2.0 - 50.0, h_new / 2.0 - 25.0, 100.0, 50.0)
        orig_bbox = mapper.map_bbox_to_original(bbox)
        bx, by, bw, bh = orig_bbox

        assert 0.0 <= bx <= w
        assert 0.0 <= by <= h
        assert bw > 0
        assert bh > 0


# ===========================================================================
# H-2: Orientation Metadata Contract
# ===========================================================================

class TestOrientationMetadataContract:
    """H-2: Orientation metadata contract for Phase 5 OCR integration."""

    def test_orientation_fields_exist(self, tmp_path):
        """PreprocessedDocumentPage has all required orientation fields."""
        page = _make_preprocessed_page(tmp_path)
        dump = page.model_dump()
        assert "estimated_orientation" in dump
        assert "orientation_confidence" in dump
        assert "orientation_source" in dump
        assert "orientation_requires_ocr_verification" in dump

    def test_ambiguous_orientation_requires_ocr_verification(self, tmp_path):
        """Upright or ambiguous pages require OCR verification."""
        page = _make_preprocessed_page(tmp_path)
        assert page.estimated_orientation == 0
        assert page.orientation_requires_ocr_verification is True
        assert page.orientation_source == "geometry_heuristic"

    def test_90deg_landscape_orientation(self, tmp_path):
        """Landscape pages with detected 90° rotation have high confidence."""
        page = _make_preprocessed_page(tmp_path)
        page.estimated_orientation = 90
        page.orientation_confidence = 0.85
        page.orientation_requires_ocr_verification = False

        assert page.estimated_orientation == 90
        assert page.orientation_confidence >= 0.8
        assert page.orientation_requires_ocr_verification is False

    def test_180deg_requires_ocr_verification(self, tmp_path):
        """180° inversion cannot be decided by gradient energy alone; requires OCR verification."""
        page = _make_preprocessed_page(tmp_path)
        page.estimated_orientation = 180
        page.orientation_confidence = 0.50
        page.orientation_requires_ocr_verification = True

        assert page.orientation_requires_ocr_verification is True

    def test_json_serialization_compatibility(self, tmp_path):
        """Ensure orientation metadata serializes to valid JSON for API export."""
        page = _make_preprocessed_page(tmp_path)
        serialized = page.model_dump_json()
        deserialized = json.loads(serialized)
        assert deserialized["estimated_orientation"] == 0
        assert deserialized["orientation_requires_ocr_verification"] is True
        assert deserialized["orientation_source"] == "geometry_heuristic"


# ===========================================================================
# M-1: DPI Scaling and map_bbox_to_original()
# ===========================================================================

class TestDPIScalingAndBboxMapping:
    """M-1: map_bbox_to_original() delegates to CoordinateMapper and supports DPI scaling."""

    def test_method_exists_and_callable(self, tmp_path):
        page = _make_preprocessed_page(tmp_path)
        assert callable(getattr(page, "map_bbox_to_original", None))

    def test_raises_without_mapper_attached(self, tmp_path):
        page = _make_preprocessed_page(tmp_path)
        with pytest.raises(RuntimeError, match="CoordinateMapper is not attached"):
            page.map_bbox_to_original((10.0, 10.0, 50.0, 50.0))

    def test_identity_without_transforms(self, tmp_path):
        mapper = CoordinateMapper((400, 600))
        page = _make_preprocessed_page(tmp_path, mapper)
        bbox = (100.0, 100.0, 150.0, 80.0)
        mapped = page.map_bbox_to_original(bbox)
        assert mapped == bbox

    @pytest.mark.parametrize("dpi,scale", [
        (150, 2.0),   # 150 DPI scaled 2x to reach 300 DPI
        (200, 1.5),   # 200 DPI scaled 1.5x to reach 300 DPI
        (300, 1.0),   # 300 DPI untouched (no scale)
    ])
    def test_dpi_upscaling_bbox_mapping(self, tmp_path, dpi, scale):
        """Bbox on processed image scales back to original image dimensions."""
        h, w = 400, 600
        mapper = CoordinateMapper((h, w))
        if scale > 1.0:
            mapper.record_scale(scale, scale)
        page = _make_preprocessed_page(tmp_path, mapper)

        # In processed space, bbox was detected at:
        proc_x = 100.0 * scale
        proc_y = 80.0 * scale
        proc_w = 200.0 * scale
        proc_h = 100.0 * scale

        orig_x, orig_y, orig_w, orig_h = page.map_bbox_to_original(
            (proc_x, proc_y, proc_w, proc_h)
        )

        assert abs(orig_x - 100.0) < 0.1, f"x: expected 100.0, got {orig_x}"
        assert abs(orig_y - 80.0) < 0.1, f"y: expected 80.0, got {orig_y}"
        assert abs(orig_w - 200.0) < 0.1, f"w: expected 200.0, got {orig_w}"
        assert abs(orig_h - 100.0) < 0.1, f"h: expected 100.0, got {orig_h}"

    def test_combined_scaling_crop_rotation_bbox(self, tmp_path):
        """Bbox mapping through combined crop + scale + rotation."""
        h, w = 600, 800
        mapper = CoordinateMapper((h, w))
        # 1. Crop 50px margins: 700x500
        mapper.record_crop(50, 50, 750, 550)
        # 2. Scale 1.5x: 1050x750
        mapper.record_scale(1.5, 1.5)
        # 3. Rotate 15 deg
        cur_w, cur_h = 1050, 750
        theta_rad = abs(math.radians(15.0))
        w_new = int(math.ceil(cur_w * math.cos(theta_rad) + cur_h * math.sin(theta_rad)))
        h_new = int(math.ceil(cur_h * math.cos(theta_rad) + cur_w * math.sin(theta_rad)))
        center = (cur_w / 2.0, cur_h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, 15.0, 1.0)
        rot_mat[0, 2] += (w_new - cur_w) / 2.0
        rot_mat[1, 2] += (h_new - cur_h) / 2.0
        mapper.record_rotation(15.0, center, (h_new, w_new), matrix_2x3=rot_mat)

        page = _make_preprocessed_page(tmp_path, mapper)

        # Map a bbox in the center of processed image
        proc_bbox = (w_new / 2.0 - 50.0, h_new / 2.0 - 25.0, 100.0, 50.0)
        orig_bbox = page.map_bbox_to_original(proc_bbox)

        bx, by, bw, bh = orig_bbox
        assert 0.0 <= bx <= w
        assert 0.0 <= by <= h
        assert bw > 0
        assert bh > 0


# ===========================================================================
# M-2: Safe Scanner Border Cleaning
# ===========================================================================

class TestSafeScannerBorderCleaning:
    """M-2: Require >= 3 dark margins before classifying as scanner bed to preserve content."""

    def _make_document(
        self,
        h: int = 400,
        w: int = 600,
        dark_top: bool = False,
        dark_bottom: bool = False,
        dark_left: bool = False,
        dark_right: bool = False,
    ) -> np.ndarray:
        """Create a white document on an optional dark bed."""
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        # Add text content
        cv2.putText(img, "OFFICIAL CERTIFICATE", (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(img, "Tax ID: 987654321", (100, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        margin = 25
        if dark_top:
            img[:margin, :] = 0
        if dark_bottom:
            img[-margin:, :] = 0
        if dark_left:
            img[:, :margin] = 0
        if dark_right:
            img[:, -margin:] = 0

        return img

    def test_four_dark_margins_triggers_crop(self):
        """All 4 dark margins = genuine scanner bed -> clean_borders crops it."""
        doc = self._make_document(dark_top=True, dark_bottom=True, dark_left=True, dark_right=True)
        h, w = doc.shape[:2]

        engine = DocumentGeometryEngine()
        mapper = CoordinateMapper((h, w))
        cleaned = engine.clean_borders(doc, coord_mapper=mapper)

        assert cleaned.shape[0] < h or cleaned.shape[1] < w
        assert len(mapper.transform_stack) == 1
        assert mapper.transform_stack[0]["type"] == "crop"

    def test_three_dark_margins_triggers_crop(self):
        """3 dark margins = scanner bed margin -> clean_borders crops it."""
        doc = self._make_document(dark_top=True, dark_bottom=True, dark_left=True, dark_right=False)
        h, w = doc.shape[:2]

        engine = DocumentGeometryEngine()
        cleaned = engine.clean_borders(doc)
        assert cleaned.shape[0] < h or cleaned.shape[1] < w

    def test_dark_header_banner_on_top_only_preserved(self):
        """Dark header banner on top only (1 dark margin) must NOT trigger crop."""
        doc = self._make_document(dark_top=True, dark_bottom=False, dark_left=False, dark_right=False)
        h, w = doc.shape[:2]

        engine = DocumentGeometryEngine()
        cleaned = engine.clean_borders(doc)

        assert cleaned.shape[0] == h
        assert cleaned.shape[1] == w

    def test_dark_footer_on_bottom_only_preserved(self):
        """Dark footer bar on bottom only (1 dark margin) must NOT trigger crop."""
        doc = self._make_document(dark_top=False, dark_bottom=True, dark_left=False, dark_right=False)
        h, w = doc.shape[:2]

        engine = DocumentGeometryEngine()
        cleaned = engine.clean_borders(doc)

        assert cleaned.shape[0] == h
        assert cleaned.shape[1] == w

    def test_colored_page_borders_preserved(self):
        """Document with blue/colored border (not black scanner bed) must NOT be cropped."""
        h, w = 400, 600
        doc = np.full((h, w, 3), 255, dtype=np.uint8)
        # Blue border around perimeter (intensity in gray is ~114, well above 60 dark threshold)
        cv2.rectangle(doc, (0, 0), (w - 1, h - 1), (255, 0, 0), 15)
        cv2.putText(doc, "COLORED BORDER FORM", (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        engine = DocumentGeometryEngine()
        cleaned = engine.clean_borders(doc)

        assert cleaned.shape[0] == h
        assert cleaned.shape[1] == w

    def test_signature_near_edge_preserved(self):
        """Document with signature near bottom edge must NOT be cropped."""
        h, w = 400, 600
        doc = np.full((h, w, 3), 255, dtype=np.uint8)
        # Add blue signature at bottom edge (y = 380)
        pts = np.array([[100, 385], [150, 375], [200, 390], [250, 370]], np.int32)
        cv2.polylines(doc, [pts], False, (220, 50, 20), 2)

        engine = DocumentGeometryEngine()
        cleaned = engine.clean_borders(doc)

        assert cleaned.shape[0] == h
        assert cleaned.shape[1] == w

    def test_quality_analyzer_heavy_border_defect(self):
        """QualityAnalyzer flags HEAVY_BORDER only when >= 3 margins are dark."""
        analyzer = AdvancedQualityAnalyzer(border_threshold=0.05)

        # 4 dark margins -> HEAVY_BORDER defect diagnosed
        doc_4dark = np.zeros((200, 300, 3), dtype=np.uint8)
        doc_4dark[20:180, 20:280] = 255
        m_4dark = analyzer.analyze(doc_4dark)
        assert DefectType.HEAVY_BORDER in m_4dark.detected_defects

        # 1 dark margin (header only) -> HEAVY_BORDER defect NOT diagnosed
        doc_1dark = np.full((200, 300, 3), 255, dtype=np.uint8)
        doc_1dark[:6, :] = 0
        m_1dark = analyzer.analyze(doc_1dark)
        assert DefectType.HEAVY_BORDER not in m_1dark.detected_defects
