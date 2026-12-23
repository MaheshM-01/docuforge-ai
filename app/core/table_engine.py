"""
DocuForge AI - Table Detection & Extraction Subsystem
Extracts structured tabular data via lattice vector analysis and coordinate cell alignment clustering.
"""

from pathlib import Path
from typing import List, Optional, Union
import numpy as np
try:
    import pdfplumber
except ImportError:
    pdfplumber = None

from app.models.document import BoundingBox, OCRLine, TableCell, TableData


class TableExtractionEngine:
    def extract_from_pdf(self, pdf_path: Union[str, Path], page_num: int) -> List[TableData]:
        tables: List[TableData] = []
        if pdfplumber is None:
            return tables
        path_str = str(pdf_path)

        try:
            with pdfplumber.open(path_str) as pdf:
                if page_num < 1 or page_num > len(pdf.pages):
                    return tables

                page = pdf.pages[page_num - 1]
                found = page.find_tables(table_settings={
                    "vertical_strategy": "lines",
                    "horizontal_strategy": "lines",
                    "snap_tolerance": 4,
                    "join_tolerance": 4,
                })

                # If strict lines yield no tables, attempt text alignment strategy
                if not found:
                    found = page.find_tables(table_settings={
                        "vertical_strategy": "text",
                        "horizontal_strategy": "text",
                        "snap_tolerance": 5,
                    })

                for tbl_idx, tbl in enumerate(found):
                    extracted = tbl.extract()
                    if not extracted or len(extracted) < 2:
                        continue

                    # Filter out empty rows
                    cleaned_rows = []
                    for row in extracted:
                        cleaned = [str(c or "").strip() for c in row]
                        if any(len(c) > 0 for c in cleaned):
                            cleaned_rows.append(cleaned)

                    if len(cleaned_rows) < 2:
                        continue

                    headers = cleaned_rows[0]
                    body_data = cleaned_rows[1:]
                    t_bbox = BoundingBox(
                        x1=tbl.bbox[0],
                        y1=tbl.bbox[1],
                        x2=tbl.bbox[2],
                        y2=tbl.bbox[3]
                    )

                    cells: List[TableCell] = []
                    for r_idx, row in enumerate(cleaned_rows):
                        for c_idx, val in enumerate(row):
                            cells.append(
                                TableCell(
                                    row=r_idx,
                                    col=c_idx,
                                    text=val,
                                    bbox=t_bbox,
                                    is_header=(r_idx == 0)
                                )
                            )

                    tables.append(
                        TableData(
                            page=page_num,
                            table_index=tbl_idx,
                            bbox=t_bbox,
                            rows=len(cleaned_rows),
                            cols=len(headers),
                            headers=headers,
                            cells=cells,
                            data=body_data,
                            confidence=0.92,
                            extraction_method="lattice_vector"
                        )
                    )
        except Exception as ex:
            # Safe recovery - fallback will catch scanned tables
            pass

        return tables

    def extract_from_ocr_lines(self, lines: List[OCRLine], page_num: int) -> List[TableData]:
        """
        Heuristic Table Clustering for scanned documents without vector grid lines.
        Identifies parallel multi-column lines with matching horizontal layout geometry.
        """
        if len(lines) < 6:
            return []

        # 1. Group lines by row (using y-tolerance)
        sorted_lines = sorted(lines, key=lambda l: l.bbox.y1)
        heights = [l.bbox.height for l in lines]
        row_tol = float(np.median(heights)) * 0.50 if heights else 10.0

        rows: List[List[OCRLine]] = []
        curr_row = [sorted_lines[0]]

        for l in sorted_lines[1:]:
            if abs(l.bbox.y1 - curr_row[0].bbox.y1) <= row_tol:
                curr_row.append(l)
            else:
                rows.append(sorted(curr_row, key=lambda x: x.bbox.x1))
                curr_row = [l]
        if curr_row:
            rows.append(sorted(curr_row, key=lambda x: x.bbox.x1))

        # 2. Identify candidate table rows (rows with >= 3 distinct columns)
        table_rows: List[List[OCRLine]] = []
        for r in rows:
            if len(r) >= 3:
                table_rows.append(r)

        if len(table_rows) < 3:
            return []

        # Normalize column counts to modal count
        col_counts = [len(r) for r in table_rows]
        target_cols = max(set(col_counts), key=col_counts.count)
        consistent_rows = [r for r in table_rows if len(r) == target_cols]

        if len(consistent_rows) < 3:
            return []

        # 3. Assemble Table
        headers = [c.text for c in consistent_rows[0]]
        data = [[c.text for c in r] for r in consistent_rows[1:]]

        all_boxes = [c.bbox for r in consistent_rows for c in r]
        table_bbox = BoundingBox(
            x1=min(b.x1 for b in all_boxes),
            y1=min(b.y1 for b in all_boxes),
            x2=max(b.x2 for b in all_boxes),
            y2=max(b.y2 for b in all_boxes),
        )

        cells: List[TableCell] = []
        for r_idx, r in enumerate(consistent_rows):
            for c_idx, c in enumerate(r):
                cells.append(
                    TableCell(
                        row=r_idx,
                        col=c_idx,
                        text=c.text,
                        bbox=c.bbox,
                        confidence=c.confidence,
                        is_header=(r_idx == 0)
                    )
                )

        return [
            TableData(
                page=page_num,
                table_index=0,
                bbox=table_bbox,
                rows=len(consistent_rows),
                cols=target_cols,
                headers=headers,
                cells=cells,
                data=data,
                confidence=0.82,
                extraction_method="stream_heuristic"
            )
        ]

