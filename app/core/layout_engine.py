"""
DocuForge AI - Spatial Layout Analysis Subsystem
Implements 2D XY-Cut partitioning, reading-order graph sorting, and structural block classification.
"""

from typing import List, Tuple
import numpy as np

from app.models.document import BoundingBox, OCRLine, BlockType


class SpatialLayoutEngine:
    def __init__(self, line_height_factor: float = 0.60, column_gutter_min: float = 25.0):
        self.line_height_factor = line_height_factor
        self.column_gutter_min = column_gutter_min

    def sort_reading_order(self, lines: List[OCRLine]) -> List[OCRLine]:
        """
        Sort lines by 2D spatial reading flow (top-to-bottom, left-to-right columns).
        Prevents column interleaved text corruption in multi-column invoices.
        """
        if len(lines) <= 1:
            for idx, line in enumerate(lines):
                line.reading_order_idx = idx
            return lines

        # 1. Separate rotated vertical margin stamps from horizontal body lines
        vertical_margin_lines: List[OCRLine] = []
        body_lines: List[OCRLine] = []
        for l in lines:
            if l.bbox.height > max(32.0, l.bbox.width * 1.8):
                vertical_margin_lines.append(l)
            else:
                body_lines.append(l)
        if not body_lines:
            body_lines = list(lines)
            vertical_margin_lines = []

        # 2. Identify median line height across horizontal body lines only
        heights = [l.bbox.height for l in body_lines if l.bbox.height > 2.0]
        median_height = float(np.median(heights)) if heights else 18.0
        row_tolerance = median_height * self.line_height_factor

        # 3. Detect Columns (Check for prominent vertical gutters)
        columns = self._partition_columns(body_lines)
        ordered_lines: List[OCRLine] = []

        for col_lines in columns:
            # Sort vertically by y1 coordinate within the column
            sorted_y = sorted(col_lines, key=lambda l: l.bbox.y1)
            rows: List[List[OCRLine]] = []
            current_row: List[OCRLine] = [sorted_y[0]]

            for line in sorted_y[1:]:
                # If y-overlap or y1 alignment is within row_tolerance, consider it the same line/row
                y_overlap = min(line.bbox.y2, current_row[0].bbox.y2) - max(line.bbox.y1, current_row[0].bbox.y1)
                if abs(line.bbox.y1 - current_row[0].bbox.y1) <= row_tolerance or y_overlap >= (median_height * 0.45):
                    current_row.append(line)
                else:
                    # Sort row horizontally (left to right)
                    rows.append(sorted(current_row, key=lambda l: l.bbox.x1))
                    current_row = [line]

            if current_row:
                rows.append(sorted(current_row, key=lambda l: l.bbox.x1))

            for row in rows:
                ordered_lines.extend(row)

        if vertical_margin_lines:
            ordered_lines.extend(sorted(vertical_margin_lines, key=lambda l: (l.bbox.y1, l.bbox.x1)))

        # Assign reading order index
        for idx, line in enumerate(ordered_lines):
            line.reading_order_idx = idx

        return ordered_lines

    def _partition_columns(self, lines: List[OCRLine]) -> List[List[OCRLine]]:
        """Splits page elements into distinct vertical column partitions when a gutter exists."""
        if len(lines) < 6:
            return [lines]

        min_x = min(l.bbox.x1 for l in lines)
        max_x = max(l.bbox.x2 for l in lines)
        page_width = max_x - min_x

        if page_width <= self.column_gutter_min * 2:
            return [lines]

        # Exclude full-width banners from blocking detection of multi-column central gutters
        narrow_lines = [l for l in lines if l.bbox.width < (page_width * 0.65)]
        hist_lines = narrow_lines if len(narrow_lines) >= 6 else lines

        # Build 1D horizontal histogram
        num_bins = 100
        bin_width = page_width / num_bins
        hist = np.zeros(num_bins, dtype=int)

        for line in hist_lines:
            start_bin = int(max(0, min(num_bins - 1, (line.bbox.x1 - min_x) / bin_width)))
            end_bin = int(max(0, min(num_bins - 1, (line.bbox.x2 - min_x) / bin_width)))
            hist[start_bin:end_bin + 1] += 1

        # Look for continuous zero/low bins in the central 50% of the document
        low_threshold = 1
        central_start = int(num_bins * 0.25)
        central_end = int(num_bins * 0.75)

        split_x: float = -1.0
        for b in range(central_start, central_end):
            if hist[b] <= low_threshold and hist[b + 1] <= low_threshold:
                split_x = min_x + (b * bin_width)
                break

        if split_x > 0:
            banners = [l for l in lines if l.bbox.width >= (page_width * 0.65)]
            left_col = [l for l in narrow_lines if l.bbox.x2 <= split_x + (bin_width * 2)]
            right_col = [l for l in narrow_lines if l.bbox.x1 > split_x - (bin_width * 2)]
            assigned = set(id(l) for l in left_col)
            right_col = [l for l in right_col if id(l) not in assigned]
            assigned.update(id(l) for l in right_col)
            remaining = [l for l in narrow_lines if id(l) not in assigned]
            if left_col and right_col and (len(left_col) + len(right_col)) >= len(narrow_lines) * 0.85:
                parts: List[List[OCRLine]] = []
                min_col_y = min(min(c.bbox.y1 for c in left_col), min(c.bbox.y1 for c in right_col))
                top_banners = [l for l in banners if l.bbox.y1 <= min_col_y]
                bottom_banners = [l for l in banners if id(l) not in set(id(tb) for tb in top_banners)]
                if top_banners:
                    parts.append(top_banners)
                parts.append(left_col)
                parts.append(right_col)
                if remaining:
                    parts.append(remaining)
                if bottom_banners:
                    parts.append(bottom_banners)
                return parts

        return [lines]

    def classify_block_type(self, text: str, bbox: BoundingBox, page_height: float) -> BlockType:
        """Heuristic semantic block classifier."""
        lower = text.lower().strip()
        # Header / Title detection
        if (bbox.y1 < page_height * 0.15) and (len(text) < 60) and any(kw in lower for kw in ["invoice", "tax invoice", "statement", "bill of supply", "purchase order"]):
            return BlockType.HEADER

        # Key-Value pattern
        if ":" in text or any(lower.startswith(p) for p in ["gstin", "pan", "date", "inv no", "bill to", "ship to", "total"]):
            return BlockType.KEY_VALUE

        # Footer
        if bbox.y2 > page_height * 0.90:
            return BlockType.FOOTER

        return BlockType.PARAGRAPH

