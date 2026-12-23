"""
Universal AI Document Intelligence Platform — Coordinate Mapping Subsystem
Maintains forward and inverse coordinate transformations across image resizing,
cropping, rotation, deskewing, and perspective transformations, enabling downstream OCR
bounding boxes to map precisely back to raw original document coordinates.
"""

from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np
from configs.logging_config import logger


class CoordinateMapper:
    """
    Maintains a sequential stack of spatial transformations and provides
    both forward and inverse mapping for points, bounding boxes, and polygons.
    """

    def __init__(self, original_shape: Tuple[int, int]):
        """
        Args:
            original_shape: (height, width) of the pristine original image.
        """
        self.original_height, self.original_width = original_shape[:2]
        self.current_height, self.current_width = self.original_height, self.original_width
        # Operations stack: list of (op_type, params, matrix)
        self.transform_stack: List[Dict[str, Any]] = []

    def record_crop(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """Record a cropping window."""
        self.transform_stack.append({
            "type": "crop",
            "x0": float(x0),
            "y0": float(y0),
            "x1": float(x1),
            "y1": float(y1),
            "prev_shape": (self.current_height, self.current_width),
        })
        self.current_width = int(x1 - x0)
        self.current_height = int(y1 - y0)

    def record_scale(self, scale_x: float, scale_y: float) -> None:
        """Record image scaling/resizing."""
        self.transform_stack.append({
            "type": "scale",
            "scale_x": float(scale_x),
            "scale_y": float(scale_y),
            "prev_shape": (self.current_height, self.current_width),
        })
        self.current_width = int(round(self.current_width * scale_x))
        self.current_height = int(round(self.current_height * scale_y))

    def record_rotation(
        self,
        angle_deg: float,
        center: Tuple[float, float],
        new_shape: Tuple[int, int],
        matrix_2x3: Optional[np.ndarray] = None,
    ) -> None:
        """
        Record affine rotation / deskew with optional adjusted 2x3 affine matrix for expanded canvas.
        """
        if matrix_2x3 is not None:
            M = np.array(matrix_2x3, dtype=np.float64)
        else:
            M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

        # Extend to 3x3 for exact mathematical inversion
        M_3x3 = np.eye(3, dtype=np.float64)
        M_3x3[:2, :] = M[:2, :]
        M_inv = np.linalg.inv(M_3x3)

        self.transform_stack.append({
            "type": "rotation",
            "angle_deg": float(angle_deg),
            "center": (float(center[0]), float(center[1])),
            "matrix": M_3x3.tolist(),
            "matrix_inv": M_inv.tolist(),
            "prev_shape": (self.current_height, self.current_width),
        })
        self.current_height, self.current_width = new_shape[:2]

    def record_perspective(self, src_pts: np.ndarray, dst_pts: np.ndarray, new_shape: Tuple[int, int]) -> None:
        """Record perspective warp."""
        M = cv2.getPerspectiveTransform(src_pts.astype(np.float32), dst_pts.astype(np.float32))
        M_inv = np.linalg.inv(M)
        self.transform_stack.append({
            "type": "perspective",
            "matrix": M.tolist(),
            "matrix_inv": M_inv.tolist(),
            "prev_shape": (self.current_height, self.current_width),
        })
        self.current_height, self.current_width = new_shape[:2]

    def map_point_to_original(self, x: float, y: float, clamp: bool = False) -> Tuple[float, float]:
        """
        Maps a 2D point (x, y) from the current preprocessed image coordinate space
        backwards through all applied transforms to pristine original image coordinates.

        Args:
            x: X-coordinate in preprocessed image space.
            y: Y-coordinate in preprocessed image space.
            clamp: If True, clamps to [0, original_width/height]. Default is False to
                   preserve mathematical invertibility without silently masking out-of-bounds points.

        Returns:
            (orig_x, orig_y) in original image coordinates.
        """
        curr_x, curr_y = float(x), float(y)

        # Traverse transformations in reverse
        for op in reversed(self.transform_stack):
            op_type = op["type"]

            if op_type == "crop":
                curr_x += op["x0"]
                curr_y += op["y0"]

            elif op_type == "scale":
                curr_x /= op["scale_x"]
                curr_y /= op["scale_y"]

            elif op_type in ("rotation", "perspective"):
                # Apply inverse matrix
                M_inv = np.array(op["matrix_inv"], dtype=np.float64)
                pt = np.array([curr_x, curr_y, 1.0], dtype=np.float64)
                res = M_inv @ pt
                if abs(res[2]) > 1e-7:
                    curr_x = res[0] / res[2]
                    curr_y = res[1] / res[2]
                else:
                    curr_x = res[0]
                    curr_y = res[1]

        if clamp:
            curr_x = max(0.0, min(float(self.original_width), curr_x))
            curr_y = max(0.0, min(float(self.original_height), curr_y))

        return round(curr_x, 2), round(curr_y, 2)

    def map_point_to_transformed(self, x: float, y: float, clamp: bool = False) -> Tuple[float, float]:
        """
        Maps a 2D point (x, y) forward from original coordinates to preprocessed space.

        Args:
            x: X-coordinate in original image space.
            y: Y-coordinate in original image space.
            clamp: If True, clamps to [0, current_width/height]. Default is False to
                   preserve exact mathematical forward projection.

        Returns:
            (trans_x, trans_y) in preprocessed image coordinates.
        """
        curr_x, curr_y = float(x), float(y)

        for op in self.transform_stack:
            op_type = op["type"]

            if op_type == "crop":
                curr_x -= op["x0"]
                curr_y -= op["y0"]

            elif op_type == "scale":
                curr_x *= op["scale_x"]
                curr_y *= op["scale_y"]

            elif op_type in ("rotation", "perspective"):
                M = np.array(op["matrix"], dtype=np.float64)
                pt = np.array([curr_x, curr_y, 1.0], dtype=np.float64)
                res = M @ pt
                if abs(res[2]) > 1e-7:
                    curr_x = res[0] / res[2]
                    curr_y = res[1] / res[2]
                else:
                    curr_x = res[0]
                    curr_y = res[1]

        if clamp:
            curr_x = max(0.0, min(float(self.current_width), curr_x))
            curr_y = max(0.0, min(float(self.current_height), curr_y))

        return round(curr_x, 2), round(curr_y, 2)

    def is_within_original_bounds(self, x: float, y: float, tolerance: float = 1.0) -> bool:
        """Returns True if (x, y) is within pristine original image bounds."""
        return (-tolerance <= x <= float(self.original_width) + tolerance) and \
               (-tolerance <= y <= float(self.original_height) + tolerance)

    def is_within_transformed_bounds(self, x: float, y: float, tolerance: float = 1.0) -> bool:
        """Returns True if (x, y) is within current canvas bounds."""
        return (-tolerance <= x <= float(self.current_width) + tolerance) and \
               (-tolerance <= y <= float(self.current_height) + tolerance)

    def map_bbox_to_original(
        self,
        bbox: Tuple[float, float, float, float],
        clamp: bool = True,
    ) -> Tuple[float, float, float, float]:
        """
        Maps a bounding box [x, y, w, h] from preprocessed coordinates back to original.
        Accounts for rotations by projecting all 4 corners and taking the bounding envelope.

        Args:
            bbox: (x, y, w, h) in preprocessed image coordinates.
            clamp: If True (default), clamp resulting bbox coordinates within original image bounds.

        Returns:
            (min_x, min_y, w, h) in pristine original image coordinates.
        """
        x, y, w, h = bbox
        corners = [
            (x, y),
            (x + w, y),
            (x + w, y + h),
            (x, y + h),
        ]
        orig_corners = [self.map_point_to_original(cx, cy, clamp=clamp) for cx, cy in corners]
        orig_xs = [pt[0] for pt in orig_corners]
        orig_ys = [pt[1] for pt in orig_corners]

        min_x = min(orig_xs)
        min_y = min(orig_ys)
        max_x = max(orig_xs)
        max_y = max(orig_ys)

        if clamp:
            min_x = max(0.0, min(float(self.original_width), min_x))
            min_y = max(0.0, min(float(self.original_height), min_y))
            max_x = max(0.0, min(float(self.original_width), max_x))
            max_y = max(0.0, min(float(self.original_height), max_y))

        orig_w = max_x - min_x
        orig_h = max_y - min_y

        return round(min_x, 2), round(min_y, 2), round(orig_w, 2), round(orig_h, 2)

    def map_polygon_to_original(self, polygon: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Maps an ordered polygon vertex list to original coordinates."""
        return [self.map_point_to_original(px, py) for px, py in polygon]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize transformation state to dictionary."""
        return {
            "original_shape": (self.original_height, self.original_width),
            "final_shape": (self.current_height, self.current_width),
            "transform_count": len(self.transform_stack),
            "transforms": self.transform_stack,
        }
