"""
DocuForge Enterprise Telecom KYC - Comb Box & Cell Digit Segmentation Subsystem
Isolates individual character/digit cells from segmented grid boxes and cleans border lines.
"""

from typing import List, Tuple
import cv2
import numpy as np


class CombBoxExtractor:
    @classmethod
    def extract_comb_cells(
        cls,
        image: np.ndarray,
        expected_cells: int,
        border_trim_pct: float = 0.12
    ) -> List[np.ndarray]:
        """
        Segments a comb-box grid ROI into individual cell patches and removes border line artifacts.
        
        Args:
            image: 2D or 3D numpy array representing the bounding ROI of the comb box.
            expected_cells: Number of cells in the grid (e.g. 12 for Aadhaar, 10 for Mobile).
            border_trim_pct: Percentage of outer border pixels to trim from each cell to eliminate lines.
        """
        if image is None or image.size == 0 or expected_cells <= 0:
            return []

        h, w = image.shape[:2]
        cell_width = w / float(expected_cells)
        cells: List[np.ndarray] = []

        for i in range(expected_cells):
            x1 = int(round(i * cell_width))
            x2 = int(round((i + 1) * cell_width))
            cell_patch = image[:, x1:x2].copy()

            # Clean borders to eliminate vertical/horizontal grid lines
            ch, cw = cell_patch.shape[:2]
            px = int(cw * border_trim_pct)
            py = int(ch * border_trim_pct)

            if cw - 2 * px > 4 and ch - 2 * py > 4:
                cleaned_patch = cell_patch[py:ch - py, px:cw - px]
            else:
                cleaned_patch = cell_patch

            cells.append(cleaned_patch)

        return cells

    @classmethod
    def binarize_cell(cls, cell: np.ndarray) -> np.ndarray:
        """Binarizes individual cell patch for high-contrast character reading."""
        if len(cell.shape) == 3:
            gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        else:
            gray = cell.copy()

        # CLAHE + Otsu
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)
        _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return thresh

    @classmethod
    def cell_has_content(cls, cell: np.ndarray, min_ink_ratio: float = 0.03) -> bool:
        """Determines if a cell actually contains handwritten ink vs empty blank box."""
        thresh = cls.binarize_cell(cell)
        white_pixels = np.count_nonzero(thresh)
        total_pixels = thresh.size
        return (white_pixels / float(total_pixels)) >= min_ink_ratio

