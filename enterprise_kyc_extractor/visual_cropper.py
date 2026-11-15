"""
DocuForge Enterprise Telecom KYC - Visual Evidence & Chrominance Segmentation Subsystem
Segments customer photo, signatures, and official blue-ink rubber stamps using HSV color space.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple
import cv2
import numpy as np

from enterprise_kyc_extractor.config import AIRTEL_CAF_ROIS
from enterprise_kyc_extractor.core.interfaces import IVisualEvidenceExtractor


class VisualEvidenceCropper(IVisualEvidenceExtractor):
    """Concrete implementation of IVisualEvidenceExtractor for customer photos, signatures, and retailer stamps."""

    @classmethod
    def crop_roi(
        cls,
        image: np.ndarray,
        roi_name: str,
        margin: int = 0,
        rois_map: Optional[Dict[str, Tuple[float, float, float, float]]] = None
    ) -> Optional[np.ndarray]:
        """Extracts an image patch by normalized ROI coordinates."""
        target_map = rois_map if rois_map is not None else AIRTEL_CAF_ROIS
        if image is None or image.size == 0 or roi_name not in target_map:
            return None

        h, w = image.shape[:2]
        ymin, xmin, ymax, xmax = target_map[roi_name]

        y1 = max(0, int(round(ymin * h)) - margin)
        x1 = max(0, int(round(xmin * w)) - margin)
        y2 = min(h, int(round(ymax * h)) + margin)
        x2 = min(w, int(round(xmax * w)) + margin)

        if y2 <= y1 or x2 <= x1:
            return None

        return image[y1:y2, x1:x2].copy()

    @classmethod
    def detect_blue_ink_stamp(
        cls,
        roi: np.ndarray,
        min_blue_ratio: float = 0.01
    ) -> Tuple[bool, float]:
        """
        Detects blue/violet official rubber stamps and ballpoint signatures using HSV chrominance mask.
        """
        if roi is None or roi.size == 0:
            return False, 0.0

        if len(roi.shape) == 2:
            return False, 0.0

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Standard Indian blue/purple stamp ink HSV range
        lower_blue = np.array([95, 50, 50])
        upper_blue = np.array([140, 255, 255])
        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

        blue_pixels = np.count_nonzero(blue_mask)
        total_pixels = blue_mask.size
        ratio = blue_pixels / float(total_pixels)

        has_stamp = ratio >= min_blue_ratio
        confidence = min(1.0, 0.75 + (ratio * 5.0)) if has_stamp else 0.90
        return bool(has_stamp), float(round(confidence, 4))

    @classmethod
    def extract_and_save_all(
        cls,
        image: np.ndarray,
        output_dir: Path
    ) -> Dict[str, str]:
        """
        Extracts and persists subscriber photo, signature, retailer stamp, and employee stamp to disk.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results: Dict[str, str] = {}

        # 1. Customer Photo (JPEG)
        photo = cls.crop_roi(image, "customer_photo")
        if photo is not None and photo.size > 0:
            photo_path = output_dir / "customer_photo.jpg"
            cv2.imwrite(str(photo_path), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
            results["customer_photo_path"] = str(photo_path)

        # 2. Customer Signature (PNG)
        sig = cls.crop_roi(image, "customer_signature")
        if sig is not None and sig.size > 0:
            sig_path = output_dir / "customer_signature.png"
            cv2.imwrite(str(sig_path), sig)
            results["customer_signature_path"] = str(sig_path)

        # 3. Retailer Stamp (PNG)
        retailer = cls.crop_roi(image, "retailer_stamp")
        if retailer is not None and retailer.size > 0:
            ret_path = output_dir / "retailer_stamp.png"
            cv2.imwrite(str(ret_path), retailer)
            results["retailer_stamp_path"] = str(ret_path)

        # 4. Employee Stamp (PNG)
        employee = cls.crop_roi(image, "employee_stamp")
        if employee is not None and employee.size > 0:
            emp_path = output_dir / "employee_stamp.png"
            cv2.imwrite(str(emp_path), employee)
            results["employee_stamp_path"] = str(emp_path)

        return results
