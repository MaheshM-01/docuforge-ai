"""
Universal AI Document Intelligence Platform — Advanced Document Geometry Engine
Provides four-corner boundary detection, perspective rectification, Hough/contour deskewing,
orientation normalization, and coordinate-traceable margin cropping.
"""

import math
from typing import Tuple, List, Optional
import cv2
import numpy as np

from preprocessing.coordinate_mapper import CoordinateMapper
from configs.logging_config import logger


class DocumentGeometryEngine:
    """
    Precision document geometry and spatial rectification engine.
    Corrects skew, perspective, and orientation while strictly preserving
    coordinate transformations for downstream OCR localization.
    """

    def __init__(
        self,
        min_deskew_angle: float = 0.5,
        max_deskew_angle: float = 45.0,
        min_contour_area_pct: float = 0.45,
    ):
        self.min_deskew_angle = min_deskew_angle
        self.max_deskew_angle = max_deskew_angle
        self.min_contour_area_pct = min_contour_area_pct

    def deskew(
        self,
        image: np.ndarray,
        coord_mapper: Optional[CoordinateMapper] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Estimate and correct document skew using Hough Line Transform and text contour heuristics.
        """
        if image is None or image.size == 0:
            return image, 0.0

        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        # Edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=100,
            minLineLength=int(w * 0.15),
            maxLineGap=15,
        )

        angles: List[float] = []
        if lines is not None and len(lines) > 0:
            for line in lines.reshape(-1, 4):
                x1, y1, x2, y2 = line
                dx = float(x2 - x1)
                dy = float(y2 - y1)
                if dx == 0:
                    continue
                angle = math.degrees(math.atan2(dy, dx))
                if -self.max_deskew_angle <= angle <= self.max_deskew_angle:
                    angles.append(angle)

        # Fallback to minimum area bounding box on text contours
        if not angles:
            thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
            coords = np.column_stack(np.where(thresh > 0))
            if len(coords) > 50:
                rect = cv2.minAreaRect(coords)
                angle = rect[-1]
                if angle < -45.0:
                    angle = -(90.0 + angle)
                else:
                    angle = -angle
                if -self.max_deskew_angle <= angle <= self.max_deskew_angle:
                    angles.append(angle)

        if not angles:
            return image, 0.0

        median_angle = float(np.median(angles))
        if abs(median_angle) < self.min_deskew_angle:
            return image, 0.0

        # -----------------------------------------------------------------
        # H-1 FIX: Expanded canvas so rotated corners are never clipped.
        # Compute exact new canvas dimensions from rotation geometry.
        # -----------------------------------------------------------------
        theta_rad = abs(math.radians(median_angle))
        cos_t = abs(math.cos(theta_rad))
        sin_t = abs(math.sin(theta_rad))
        w_new = int(math.ceil(w * cos_t + h * sin_t))
        h_new = int(math.ceil(h * cos_t + w * sin_t))

        # Rotate around original centre, then shift so the rotated image
        # sits centred in the expanded canvas.
        center_old = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center_old, median_angle, 1.0)
        rot_mat[0, 2] += (w_new - w) / 2.0  # horizontal translation shift
        rot_mat[1, 2] += (h_new - h) / 2.0  # vertical translation shift

        border_val = (255, 255, 255) if len(image.shape) == 3 else 255
        deskewed = cv2.warpAffine(
            image,
            rot_mat,
            (w_new, h_new),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_val,
        )

        if coord_mapper is not None:
            coord_mapper.record_rotation(median_angle, center_old, (h_new, w_new), matrix_2x3=rot_mat)

        logger.debug(
            "Deskewed document by %.2f degrees, expanded canvas: %dx%d -> %dx%d",
            median_angle, w, h, w_new, h_new,
        )
        return deskewed, round(median_angle, 2)

    def detect_and_correct_perspective(
        self,
        image: np.ndarray,
        coord_mapper: Optional[CoordinateMapper] = None,
    ) -> Tuple[np.ndarray, bool]:
        """
        Detect the 4 corners of a document in the image and rectify perspective distortion.
        """
        if image is None or image.size == 0:
            return image, False

        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        # Blur and threshold for contour analysis
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 75, 200)

        # Dilate edges to close gaps in borders
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        dilated = cv2.dilate(edges, kernel)

        contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

        doc_contour = None
        for c in contours:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4:
                area = cv2.contourArea(approx)
                if area >= (h * w * self.min_contour_area_pct):
                    doc_contour = approx
                    break

        if doc_contour is None:
            return image, False

        # Order corners: [top-left, top-right, bottom-right, bottom-left]
        pts = doc_contour.reshape(4, 2).astype(np.float32)
        ordered_pts = self._order_points(pts)

        # Compute output dimensions
        (tl, tr, br, bl) = ordered_pts
        width_a = np.linalg.norm(br - bl)
        width_b = np.linalg.norm(tr - tl)
        max_width = int(max(width_a, width_b))

        height_a = np.linalg.norm(tr - br)
        height_b = np.linalg.norm(tl - bl)
        max_height = int(max(height_a, height_b))

        dst_pts = np.array([
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1]
        ], dtype=np.float32)

        M = cv2.getPerspectiveTransform(ordered_pts, dst_pts)
        warped = cv2.warpPerspective(
            image,
            M,
            (max_width, max_height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255) if len(image.shape) == 3 else 255,
        )

        if coord_mapper is not None:
            coord_mapper.record_perspective(ordered_pts, dst_pts, (max_height, max_width))

        logger.info("Successfully rectified 4-corner perspective distortion to %dx%d", max_width, max_height)
        return warped, True

    def _order_points(self, pts: np.ndarray) -> np.ndarray:
        """Order coordinates: top-left, top-right, bottom-right, bottom-left."""
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]

        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    def clean_borders(
        self,
        image: np.ndarray,
        coord_mapper: Optional[CoordinateMapper] = None,
        padding: int = 8,
    ) -> np.ndarray:
        """
        Crop dark borders and scanner margins around the document page.
        """
        if image is None or image.size == 0:
            return image

        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        # Detect bright document page paper against dark scanner bed (pixels > 80)
        _, thresh = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return image

        # Find bounding box covering main document paper area
        largest = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)

        area_pct = (bw * bh) / float(w * h)
        if area_pct >= 0.50 and (x > 3 or y > 3 or (x + bw) < w - 3 or (y + bh) < h - 3):
            # -----------------------------------------------------------------
            # M-2 FIX: Require ≥3 dark margins before cropping.
            # Prevents false-positive crops on documents with a dark header
            # or footer (e.g. a banner, stamp, or dark title bar).
            # -----------------------------------------------------------------
            margin = max(4, int(min(h, w) * 0.03))
            dark_top    = bool(np.mean(gray[:margin, :]) < 60)
            dark_bottom = bool(np.mean(gray[-margin:, :]) < 60)
            dark_left   = bool(np.mean(gray[:, :margin]) < 60)
            dark_right  = bool(np.mean(gray[:, -margin:]) < 60)
            dark_margin_count = int(dark_top) + int(dark_bottom) + int(dark_left) + int(dark_right)

            if dark_margin_count < 3:
                logger.debug(
                    "clean_borders: only %d dark margins detected (need ≥3), skipping crop to preserve content",
                    dark_margin_count,
                )
                return image

            x0 = max(0, x - padding)
            y0 = max(0, y - padding)
            x1 = min(w, x + bw + padding)
            y1 = min(h, y + bh + padding)

            cropped = image[y0:y1, x0:x1]
            if coord_mapper is not None:
                coord_mapper.record_crop(x0, y0, x1, y1)

            logger.debug("Cleaned borders: cropped from (%d,%d) to (%d,%d)", w, h, x1 - x0, y1 - y0)
            return cropped

        return image

    def normalize_orientation(
        self,
        image: np.ndarray,
        coord_mapper: Optional[CoordinateMapper] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Detect 90/180/270 degree rotation using horizontal vs vertical gradient projections.
        """
        if image is None or image.size == 0:
            return image, 0

        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        # Most text documents have horizontal lines of text.
        # Compute horizontal Sobel vs vertical Sobel energy.
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

        energy_x = float(np.mean(np.abs(grad_x)))
        energy_y = float(np.mean(np.abs(grad_y)))

        # If document is landscape (w > h * 1.3) and vertical text lines are detected
        rotation_angle = 0
        if w > h * 1.3 and energy_y > energy_x * 1.35:
            rotation_angle = 90
            rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            if coord_mapper is not None:
                center = (w / 2.0, h / 2.0)
                coord_mapper.record_rotation(90.0, center, (w, h))
            return rotated, rotation_angle

        return image, 0
