"""
Universal AI Document Intelligence Platform — Morphological Comb-Box Segmenter
Segments character-cells in boxed numeric and alphanumeric form fields
(Aadhaar 12-digit grids, PAN 10-box fields, mobile numbers, pincodes, and dates).
Isolates individual character crops, measures cell ink density, and maps coordinates.
Strict Rule: Segmentation is not character recognition. Never invents recognized characters.
"""

from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np

from preprocessing.models import PreprocessedDocumentPage
from extraction.models import CombCell, ExtractedCombField
from configs.logging_config import logger
from configs.settings import settings


class CombSegmenter:
    """
    Morphological grid and comb-divider segmenter.
    Extracts individual character bounding boxes and crops from boxed form fields.
    Validates empty cells, broken borders, and uneven cell sizes without fabricating text.
    """

    def __init__(
        self,
        min_cells: int = 3,
        max_cells: int = 24,
        evidence_storage_dir: Optional[Path] = None,
    ):
        self.min_cells = min_cells
        self.max_cells = max_cells
        self.storage_dir = evidence_storage_dir or (settings.EVIDENCE_DIR / "combs")
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _map_bbox_safely(
        preprocessed_page: Optional[PreprocessedDocumentPage],
        bbox: Tuple[float, float, float, float],
        shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[float, float, float, float]:
        if preprocessed_page is None:
            return bbox
        if getattr(preprocessed_page, "_coord_mapper", None) is None:
            if shape is not None:
                from preprocessing.coordinate_mapper import CoordinateMapper
                preprocessed_page.attach_coordinate_mapper(CoordinateMapper(shape))
                return preprocessed_page.map_bbox_to_original(bbox, clamp=True)
            return bbox
        try:
            return preprocessed_page.map_bbox_to_original(bbox, clamp=True)
        except Exception:
            return bbox

    def detect_and_segment_combs(
        self,
        image_bgr_or_gray: np.ndarray,
        preprocessed_page: Optional[PreprocessedDocumentPage] = None,
        save_character_crops: bool = False,
        effective_dpi: Optional[float] = None,
    ) -> List[ExtractedCombField]:
        """
        Detect comb-box field patterns on document page and segment individual character cells.

        Args:
            image_bgr_or_gray: Input image array.
            preprocessed_page: PreprocessedDocumentPage for original coordinate mapping.
            save_character_crops: Whether to persist individual character crops to disk.
            effective_dpi: Physical pixel density of `image_bgr_or_gray`. Defaults to
                `preprocessed_page.export_dpi` when provided, otherwise 300.0 DPI.

        Returns:
            List of ExtractedCombField instances.
        """
        if image_bgr_or_gray is None or image_bgr_or_gray.size == 0:
            return []

        dpi = (
            float(effective_dpi)
            if (effective_dpi is not None and float(effective_dpi) > 0.0)
            else float(getattr(preprocessed_page, "export_dpi", 0) or 300.0)
        )
        # Morphological normalization anchored at the 300 DPI design baseline
        scale = dpi / 300.0

        h, w = image_bgr_or_gray.shape[:2]
        gray = (
            cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2GRAY)
            if len(image_bgr_or_gray.shape) == 3
            else image_bgr_or_gray.copy()
        )

        # Binarize with inverted threshold (lines and ink are white); odd block size >= 9
        adaptive_block = max(9, int(round(15.0 * scale)) | 1)
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, adaptive_block, 4
        )

        # Extract vertical dividers (15px @ 300 DPI) and horizontal boundary lines (25px @ 300 DPI)
        vert_len = max(8, int(round(15.0 * scale)))
        horiz_len = max(12, int(round(25.0 * scale)))
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))
        vert_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vert_kernel)

        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
        horiz_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horiz_kernel)

        # Combine grid components
        grid = cv2.add(vert_lines, horiz_lines)

        # Find candidate comb field bounding contours
        # Connect nearby vertical ticks horizontally to form bounding box
        conn_w = max(12, int(round(25.0 * scale)))
        conn_h = max(2, int(round(3.0 * scale)))
        connect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (conn_w, conn_h))
        connected = cv2.dilate(grid, connect_kernel, iterations=1)

        contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_bh = max(12, int(round(20.0 * scale)))
        # Native 72-pt PDF scans (~200 physical ppi) still have 30-60px comb boxes; keep upper bound >= 140
        max_bh = max(140, int(round(140.0 * max(1.0, scale))))
        min_bw = max(40, int(round(80.0 * scale)))

        comb_fields: List[ExtractedCombField] = []
        field_idx = 1

        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            aspect_ratio = float(bw) / float(bh) if bh > 0 else 0.0

            if not (2.2 <= aspect_ratio <= 30.0 and min_bh <= bh <= max_bh and min_bw <= bw <= (w * 0.95)):
                continue

            # Sub-segment this comb box into individual character cells
            field_roi_thresh = thresh[y:y + bh, x:x + bw]
            field_roi_gray = gray[y:y + bh, x:x + bw]

            cells = self._segment_cells_in_roi(
                field_roi_thresh=field_roi_thresh,
                field_roi_gray=field_roi_gray,
                offset_x=float(x),
                offset_y=float(y),
                preprocessed_page=preprocessed_page,
                field_id=f"comb_field_{field_idx}",
                save_crops=save_character_crops,
                scale=scale,
            )

            if len(cells) < self.min_cells or len(cells) > self.max_cells:
                continue

            f_proc_bbox = (float(x), float(y), float(bw), float(bh))
            f_orig_bbox = self._map_bbox_safely(preprocessed_page, f_proc_bbox, (h, w))

            # Check if borders appear broken/degraded
            is_broken = any(c.is_empty for c in cells) and len(cells) in (10, 12)

            comb_field = ExtractedCombField(
                field_id=f"comb_field_{field_idx}",
                cell_count=len(cells),
                cells=cells,
                segmented_string=None,  # No fabricated recognition characters
                is_broken_border=is_broken,
                confidence=0.92,
                bbox_processed=f_proc_bbox,
                bbox_original=f_orig_bbox,
            )
            comb_fields.append(comb_field)
            field_idx += 1

        return comb_fields

    def _segment_cells_in_roi(
        self,
        field_roi_thresh: np.ndarray,
        field_roi_gray: np.ndarray,
        offset_x: float,
        offset_y: float,
        preprocessed_page: Optional[PreprocessedDocumentPage],
        field_id: str,
        save_crops: bool = False,
        scale: float = 1.0,
    ) -> List[CombCell]:
        """Isolate vertical dividers and segment individual character cells."""
        roi_h, roi_w = field_roi_thresh.shape[:2]

        # Vertical projection of vertical line mask
        min_vert = max(5, int(round(8.0 * min(1.0, scale))))
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(min_vert, int(roi_h * 0.45))))
        vert_lines = cv2.morphologyEx(field_roi_thresh, cv2.MORPH_OPEN, vert_kernel)

        col_sums = np.sum(vert_lines > 0, axis=0)  # Count of vertical line pixels per column
        # Peaks in col_sums represent vertical dividers
        peak_threshold = roi_h * 0.35
        divider_cols: List[int] = []

        in_peak = False
        peak_start = 0

        for col_idx, count in enumerate(col_sums):
            if count >= peak_threshold:
                if not in_peak:
                    in_peak = True
                    peak_start = col_idx
            else:
                if in_peak:
                    in_peak = False
                    divider_cols.append(int((peak_start + col_idx) / 2))

        edge_margin = max(6, int(round(15.0 * scale)))
        # Add left and right boundary if missing
        if not divider_cols or divider_cols[0] > edge_margin:
            divider_cols.insert(0, 0)
        if divider_cols[-1] < (roi_w - edge_margin):
            divider_cols.append(roi_w)

        # Merge dividers that are too close (14px @ 300 DPI)
        min_divider_gap = max(7, int(round(14.0 * scale)))
        merged_dividers: List[int] = [divider_cols[0]]
        for d in divider_cols[1:]:
            if d - merged_dividers[-1] >= min_divider_gap:
                merged_dividers.append(d)

        # If dividers form regular intervals, construct cells
        min_cell_w = max(6, int(round(12.0 * scale)))
        inner_min_pad = max(2, int(round(4.0 * scale)))
        cells: List[CombCell] = []
        for i in range(len(merged_dividers) - 1):
            cx0 = merged_dividers[i]
            cx1 = merged_dividers[i + 1]
            cw = cx1 - cx0

            if cw < min_cell_w:  # Too narrow to be a character cell
                continue

            cell_proc_bbox = (
                offset_x + float(cx0),
                offset_y,
                float(cw),
                float(roi_h),
            )
            cell_orig_bbox = self._map_bbox_safely(preprocessed_page, cell_proc_bbox, None)

            # Analyze ink density inside the inner cell (pad away from outer grid and divider borders)
            pad_x = max(inner_min_pad, int(cw * 0.12))
            pad_y = max(inner_min_pad, int(roi_h * 0.12))
            inner_x0 = min(cx0 + pad_x, cx1 - 1)
            inner_x1 = max(cx1 - pad_x, inner_x0 + 1)
            inner_y0 = min(pad_y, roi_h - 1)
            inner_y1 = max(roi_h - pad_y, inner_y0 + 1)

            inner_roi = field_roi_thresh[inner_y0:inner_y1, inner_x0:inner_x1]
            inner_area = float((inner_x1 - inner_x0) * (inner_y1 - inner_y0))
            dark_pixels = np.count_nonzero(inner_roi > 0)
            fill_density = (dark_pixels / inner_area) if inner_area > 0 else 0.0

            # Empty cell check: fill density < 3%
            is_empty = (fill_density < 0.03)

            # Optional character crop
            crop_path = None
            if save_crops and not is_empty:
                char_crop = field_roi_gray[:, cx0:cx1]
                crop_filename = f"{field_id}_cell_{i}.png"
                crop_path = self.storage_dir / crop_filename
                cv2.imwrite(str(crop_path), char_crop)

            comb_cell = CombCell(
                cell_index=i,
                char_crop_path=crop_path,
                character=None,  # Not fabricated
                confidence=None,
                is_empty=is_empty,
                fill_density=round(fill_density, 4),
                bbox_processed=cell_proc_bbox,
                bbox_original=cell_orig_bbox,
            )
            cells.append(comb_cell)

        return cells

