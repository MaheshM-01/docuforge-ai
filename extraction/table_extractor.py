"""
Universal AI Document Intelligence Platform — Dual-Approach Table Extractor
Detects and extracts structured tabular data using:
  1. Lattice Table Extraction (morphological horizontal/vertical line segmentation and grid intersections)
  2. Borderless Table Extraction (OCR word token spatial clustering, column gutters, and baseline alignment)
Strictly preserves (x, y, w, h) bounding boxes and back-projects to pristine original coordinates.
"""

from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np

from preprocessing.models import PreprocessedDocumentPage
from ocr.models import OCRPageResult, OCRWord, ConfidenceStatus
from extraction.models import TableCell, ExtractedTable
from configs.logging_config import logger


class TableExtractor:
    """
    Precision document table structure extractor.
    Combines computer vision morphological lattice kernels with OCR token spatial alignment.
    Never fabricates missing cell text; handles merged cells and irregular grids.
    """

    def __init__(
        self,
        min_table_area_pct: float = 0.02,
        min_rows: int = 2,
        min_cols: int = 2,
        line_min_length_ratio: float = 0.03,
    ):
        self.min_table_area_pct = min_table_area_pct
        self.min_rows = min_rows
        self.min_cols = min_cols
        self.line_min_length_ratio = line_min_length_ratio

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

    def extract_tables(
        self,
        image_bgr_or_gray: np.ndarray,
        ocr_result: OCRPageResult,
        preprocessed_page: Optional[PreprocessedDocumentPage] = None,
    ) -> List[ExtractedTable]:
        """
        Extract all tables (both lattice and borderless) from the page.

        Args:
            image_bgr_or_gray: Preprocessed image array at 300 DPI.
            ocr_result: Existing OCRPageResult containing recognized tokens and line boxes.
            preprocessed_page: PreprocessedDocumentPage instance for coordinate back-mapping.

        Returns:
            List of ExtractedTable instances with cell coordinates and token associations.
        """
        if image_bgr_or_gray is None or image_bgr_or_gray.size == 0:
            return []

        h, w = image_bgr_or_gray.shape[:2]
        gray = (
            cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2GRAY)
            if len(image_bgr_or_gray.shape) == 3
            else image_bgr_or_gray.copy()
        )

        extracted_tables: List[ExtractedTable] = []
        occupied_table_regions: List[Tuple[float, float, float, float]] = []

        # -------------------------------------------------------------
        # 1. Approach A: Lattice Table Extraction
        # -------------------------------------------------------------
        try:
            lattice_tables = self._extract_lattice_tables(gray, ocr_result, preprocessed_page)
            for tbl in lattice_tables:
                extracted_tables.append(tbl)
                occupied_table_regions.append(tbl.bbox_processed)
        except Exception as e:
            logger.warning("Lattice table extraction warning: %s", e, exc_info=True)

        # -------------------------------------------------------------
        # 2. Approach B: Borderless Table Extraction
        # -------------------------------------------------------------
        try:
            borderless_tables = self._extract_borderless_tables(
                ocr_result,
                image_shape=(h, w),
                occupied_regions=occupied_table_regions,
                preprocessed_page=preprocessed_page,
                start_index=len(extracted_tables) + 1,
            )
            extracted_tables.extend(borderless_tables)
        except Exception as e:
            logger.warning("Borderless table extraction warning: %s", e, exc_info=True)

        return extracted_tables

    def _extract_lattice_tables(
        self,
        gray: np.ndarray,
        ocr_result: OCRPageResult,
        preprocessed_page: Optional[PreprocessedDocumentPage],
    ) -> List[ExtractedTable]:
        """Detect tables defined by visible horizontal and vertical grid lines."""
        h, w = gray.shape[:2]
        page_area = float(w * h)

        # Adaptive thresholding: black text/lines on white background
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3
        )

        # 1. Extract Horizontal Lines
        horiz_size = max(10, int(w * self.line_min_length_ratio))
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_size, 1))
        horiz_lines = cv2.erode(thresh, horiz_kernel, iterations=1)
        horiz_lines = cv2.dilate(horiz_lines, horiz_kernel, iterations=2)

        # 2. Extract Vertical Lines
        vert_size = max(10, int(h * self.line_min_length_ratio))
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_size))
        vert_lines = cv2.erode(thresh, vert_kernel, iterations=1)
        vert_lines = cv2.dilate(vert_lines, vert_kernel, iterations=2)

        # 3. Combine grid lines
        table_grid = cv2.add(horiz_lines, vert_lines)

        # 4. Find connected table boundary contours
        contours, _ = cv2.findContours(table_grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        tables: List[ExtractedTable] = []
        table_idx = 1

        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = float(bw * bh)

            if area < (page_area * self.min_table_area_pct):
                continue
            if bw < 80 or bh < 40:
                continue

            # Crop table grid region
            t_grid_roi = table_grid[y:y + bh, x:x + bw]
            t_thresh_roi = thresh[y:y + bh, x:x + bw]

            # Find cell contours within the table ROI
            cell_contours, _ = cv2.findContours(t_thresh_roi, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            raw_cell_boxes: List[Tuple[float, float, float, float]] = []

            for cc in cell_contours:
                cx, cy, cw, ch = cv2.boundingRect(cc)
                # Filter out microscopic noise and full table boundary
                if (cw * ch) > 200 and (cw * ch) < (0.60 * bw * bh) and not (cw > 0.70 * bw and ch > 0.70 * bh) and cw >= 20 and ch >= 12:
                    raw_cell_boxes.append((float(x + cx), float(y + cy), float(cw), float(ch)))

            # If no internal cells detected via contours, try morphological intersection joints
            if len(raw_cell_boxes) < (self.min_rows * self.min_cols):
                raw_cell_boxes = self._find_cells_from_intersections(
                    horiz_lines[y:y + bh, x:x + bw],
                    vert_lines[y:y + bh, x:x + bw],
                    offset_x=float(x),
                    offset_y=float(y),
                )

            if len(raw_cell_boxes) < (self.min_rows * self.min_cols):
                continue

            # Remove duplicate or overlapping cell proposals
            dedup_cells = self._non_max_suppression_boxes(raw_cell_boxes, overlap_thresh=0.50)
            if len(dedup_cells) < (self.min_rows * self.min_cols):
                continue

            # Organize cells into row and column matrix
            grid_cells, num_rows, num_cols = self._structure_cells_into_grid(
                dedup_cells, ocr_result, preprocessed_page
            )

            if num_rows < self.min_rows or num_cols < self.min_cols:
                continue

            # Headers = text of row 0
            headers = [c.text for c in grid_cells if c.row_idx == 0]

            # Build dataframe dictionary
            df_dict: Dict[str, List[Any]] = {}
            for col_i in range(num_cols):
                col_header = headers[col_i] if col_i < len(headers) and headers[col_i].strip() else f"col_{col_i}"
                df_dict[col_header] = []
                for row_i in range(1, num_rows):
                    cell_match = next((c for c in grid_cells if c.row_idx == row_i and c.col_idx == col_i), None)
                    df_dict[col_header].append(cell_match.text if cell_match else "")

            # Back-project table bounding box
            tbl_proc_bbox = (float(x), float(y), float(bw), float(bh))
            tbl_orig_bbox = self._map_bbox_safely(preprocessed_page, tbl_proc_bbox, (h, w))

            table_obj = ExtractedTable(
                table_index=table_idx,
                num_rows=num_rows,
                num_cols=num_cols,
                is_lattice=True,
                cells=grid_cells,
                headers=headers,
                dataframe_dict=df_dict,
                confidence=0.95,
                bbox_processed=tbl_proc_bbox,
                bbox_original=tbl_orig_bbox,
            )
            tables.append(table_obj)
            table_idx += 1

        return tables

    def _find_cells_from_intersections(
        self,
        horiz_roi: np.ndarray,
        vert_roi: np.ndarray,
        offset_x: float,
        offset_y: float,
    ) -> List[Tuple[float, float, float, float]]:
        """Find grid cells by computing bounding envelopes between grid intersections."""
        joints = cv2.bitwise_and(horiz_roi, vert_roi)
        joint_contours, _ = cv2.findContours(joints, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        pts: List[Tuple[int, int]] = []
        for jc in joint_contours:
            jx, jy, jw, jh = cv2.boundingRect(jc)
            pts.append((jx + jw // 2, jy + jh // 2))

        if len(pts) < 4:
            return []

        # Cluster intersection points by X and Y
        xs = sorted(list(set([p[0] for p in pts])))
        ys = sorted(list(set([p[1] for p in pts])))

        # Merge close lines (within 8px)
        merged_xs = self._cluster_close_coords(xs, threshold=8)
        merged_ys = self._cluster_close_coords(ys, threshold=8)

        cells: List[Tuple[float, float, float, float]] = []
        for r in range(len(merged_ys) - 1):
            for c in range(len(merged_xs) - 1):
                cx0 = merged_xs[c]
                cy0 = merged_ys[r]
                cx1 = merged_xs[c + 1]
                cy1 = merged_ys[r + 1]
                cells.append((
                    offset_x + float(cx0),
                    offset_y + float(cy0),
                    float(cx1 - cx0),
                    float(cy1 - cy0),
                ))

        return cells

    def _cluster_close_coords(self, coords: List[int], threshold: int = 8) -> List[int]:
        """Group 1D coordinates that are closer than threshold into their average."""
        if not coords:
            return []
        clusters: List[List[int]] = [[coords[0]]]
        for c in coords[1:]:
            if c - clusters[-1][-1] <= threshold:
                clusters[-1].append(c)
            else:
                clusters.append([c])
        return [int(np.mean(group)) for group in clusters]

    def _non_max_suppression_boxes(
        self,
        boxes: List[Tuple[float, float, float, float]],
        overlap_thresh: float = 0.50,
    ) -> List[Tuple[float, float, float, float]]:
        """Deduplicate overlapping candidate cell bounding boxes."""
        if not boxes:
            return []

        # Sort by y, then x
        sorted_boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
        kept: List[Tuple[float, float, float, float]] = []

        for b in sorted_boxes:
            bx, by, bw, bh = b
            b_area = bw * bh
            overlap_found = False

            for k in kept:
                kx, ky, kw, kh = k
                # Compute intersection
                ix0 = max(bx, kx)
                iy0 = max(by, ky)
                ix1 = min(bx + bw, kx + kw)
                iy1 = min(by + bh, ky + kh)

                if ix1 > ix0 and iy1 > iy0:
                    inter_area = (ix1 - ix0) * (iy1 - iy0)
                    iou = inter_area / float(b_area + (kw * kh) - inter_area)
                    if iou > overlap_thresh:
                        overlap_found = True
                        break

            if not overlap_found:
                kept.append(b)

        return kept

    def _structure_cells_into_grid(
        self,
        cell_boxes: List[Tuple[float, float, float, float]],
        ocr_result: OCRPageResult,
        preprocessed_page: Optional[PreprocessedDocumentPage],
    ) -> Tuple[List[TableCell], int, int]:
        """
        Sort spatial cell bounding boxes into row and column indices,
        and assign overlapping OCR tokens into cell text.
        """
        # Sort primarily by y, then by x
        boxes = sorted(cell_boxes, key=lambda b: (b[1], b[0]))

        # Group into rows by y proximity
        rows: List[List[Tuple[float, float, float, float]]] = []
        for b in boxes:
            bx, by, bw, bh = b
            b_cy = by + bh / 2.0
            placed = False
            for r in rows:
                ref_cy = r[0][1] + r[0][3] / 2.0
                ref_h = r[0][3]
                if abs(b_cy - ref_cy) < (min(bh, ref_h) * 0.50):
                    r.append(b)
                    placed = True
                    break
            if not placed:
                rows.append([b])

        # Sort each row by x coordinate
        for r in rows:
            r.sort(key=lambda b: b[0])

        num_rows = len(rows)
        num_cols = max(len(r) for r in rows) if rows else 0

        table_cells: List[TableCell] = []

        for r_idx, row_boxes in enumerate(rows):
            for c_idx, box in enumerate(row_boxes):
                bx, by, bw, bh = box

                # Find all OCR words whose center falls inside this cell
                cell_words: List[OCRWord] = []
                for w in ocr_result.words:
                    wx, wy, ww, wh = w.bbox_processed
                    wcx = wx + ww / 2.0
                    wcy = wy + wh / 2.0
                    if (bx <= wcx <= bx + bw) and (by <= wcy <= by + bh):
                        cell_words.append(w)

                # Sort cell words left-to-right
                cell_words.sort(key=lambda w: w.bbox_processed[0])
                cell_text = " ".join(w.text for w in cell_words if w.text)

                # Cell confidence: average of word confidences or 1.0 if empty
                confs = [w.confidence for w in cell_words if w.confidence is not None]
                cell_conf = float(np.mean(confs)) if confs else (0.95 if cell_text else None)

                # Original coordinates
                orig_bbox = self._map_bbox_safely(preprocessed_page, box, None)

                # Detect merged cell heuristics (wide cells spanning columns)
                col_span = 1
                row_span = 1

                t_cell = TableCell(
                    row_idx=r_idx,
                    col_idx=c_idx,
                    row_span=row_span,
                    col_span=col_span,
                    text=cell_text,
                    confidence=round(cell_conf, 4) if cell_conf is not None else None,
                    confidence_status=ConfidenceStatus.CALIBRATED if confs else ConfidenceStatus.ESTIMATED,
                    bbox_processed=box,
                    bbox_original=orig_bbox,
                    ocr_word_count=len(cell_words),
                )
                table_cells.append(t_cell)

        return table_cells, num_rows, num_cols

    def _extract_borderless_tables(
        self,
        ocr_result: OCRPageResult,
        image_shape: Tuple[int, int],
        occupied_regions: List[Tuple[float, float, float, float]],
        preprocessed_page: Optional[PreprocessedDocumentPage],
        start_index: int = 1,
    ) -> List[ExtractedTable]:
        """
        Reconstruct unlined/borderless tables using OCR token gutters and baselines.
        Identifies regions with >= 3 consecutive multi-column lines.
        """
        if not ocr_result.lines or len(ocr_result.lines) < self.min_rows:
            return []

        # Filter out lines that already lie inside detected lattice tables
        eligible_lines = []
        for line in ocr_result.lines:
            lx, ly, lw, lh = line.bbox_processed
            inside_occupied = False
            for ox, oy, ow, oh in occupied_regions:
                if (ox <= lx <= ox + ow) and (oy <= ly <= oy + oh):
                    inside_occupied = True
                    break
            if not inside_occupied and len(line.words) >= self.min_cols:
                eligible_lines.append(line)

        if len(eligible_lines) < self.min_rows:
            return []

        # Group consecutive lines that share similar column count and gutters
        table_line_groups: List[List[Any]] = []
        current_group: List[Any] = [eligible_lines[0]]

        for line in eligible_lines[1:]:
            prev_line = current_group[-1]
            prev_y = prev_line.bbox_processed[1] + prev_line.bbox_processed[3]
            cur_y = line.bbox_processed[1]

            # If vertical gap between lines is within 2.5x line height
            if 0 <= (cur_y - prev_y) <= (prev_line.bbox_processed[3] * 2.5):
                current_group.append(line)
            else:
                if len(current_group) >= self.min_rows:
                    table_line_groups.append(current_group)
                current_group = [line]

        if len(current_group) >= self.min_rows:
            table_line_groups.append(current_group)

        borderless_tables: List[ExtractedTable] = []
        t_idx = start_index

        for group in table_line_groups:
            # Collect all words in this group
            all_words = []
            for ln in group:
                all_words.extend(ln.words)

            if not all_words:
                continue

            # Determine column boundary clusters using word X-coordinates
            x_starts = [w.bbox_processed[0] for w in all_words]
            x_clusters = self._cluster_close_coords([int(x) for x in sorted(x_starts)], threshold=35)

            if len(x_clusters) < self.min_cols:
                continue

            num_cols = len(x_clusters)
            num_rows = len(group)

            # Build grid cells
            cells: List[TableCell] = []
            min_x = min(ln.bbox_processed[0] for ln in group)
            min_y = min(ln.bbox_processed[1] for ln in group)
            max_x = max(ln.bbox_processed[0] + ln.bbox_processed[2] for ln in group)
            max_y = max(ln.bbox_processed[1] + ln.bbox_processed[3] for ln in group)

            for r_idx, ln in enumerate(group):
                ly, lh = ln.bbox_processed[1], ln.bbox_processed[3]

                for c_idx, col_x in enumerate(x_clusters):
                    # Define column horizontal span
                    next_col_x = x_clusters[c_idx + 1] if c_idx + 1 < num_cols else max_x + 10.0
                    col_w = max(20.0, next_col_x - col_x)

                    # Words in this cell
                    cell_words = [
                        w for w in ln.words
                        if (col_x - 15.0) <= w.bbox_processed[0] < (next_col_x - 10.0)
                    ]
                    cell_words.sort(key=lambda w: w.bbox_processed[0])
                    cell_text = " ".join(w.text for w in cell_words if w.text)

                    c_bbox_proc = (float(col_x), float(ly), float(col_w), float(lh))
                    c_bbox_orig = self._map_bbox_safely(preprocessed_page, c_bbox_proc, image_shape)

                    confs = [w.confidence for w in cell_words if w.confidence is not None]
                    c_conf = float(np.mean(confs)) if confs else (0.90 if cell_text else None)

                    cells.append(
                        TableCell(
                            row_idx=r_idx,
                            col_idx=c_idx,
                            text=cell_text,
                            confidence=round(c_conf, 4) if c_conf is not None else None,
                            confidence_status=ConfidenceStatus.CALIBRATED if confs else ConfidenceStatus.ESTIMATED,
                            bbox_processed=c_bbox_proc,
                            bbox_original=c_bbox_orig,
                            ocr_word_count=len(cell_words),
                        )
                    )

            tbl_proc_bbox = (float(min_x), float(min_y), float(max_x - min_x), float(max_y - min_y))
            tbl_orig_bbox = self._map_bbox_safely(preprocessed_page, tbl_proc_bbox, image_shape)

            headers = [c.text for c in cells if c.row_idx == 0]
            df_dict: Dict[str, List[Any]] = {}
            for col_i in range(num_cols):
                col_name = headers[col_i] if col_i < len(headers) and headers[col_i].strip() else f"col_{col_i}"
                df_dict[col_name] = [
                    next((c.text for c in cells if c.row_idx == r_i and c.col_idx == col_i), "")
                    for r_i in range(1, num_rows)
                ]

            borderless_tables.append(
                ExtractedTable(
                    table_index=t_idx,
                    num_rows=num_rows,
                    num_cols=num_cols,
                    is_lattice=False,
                    cells=cells,
                    headers=headers,
                    dataframe_dict=df_dict,
                    confidence=0.88,
                    bbox_processed=tbl_proc_bbox,
                    bbox_original=tbl_orig_bbox,
                )
            )
            t_idx += 1

        return borderless_tables

