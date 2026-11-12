"""
DocuForge Enterprise Telecom KYC - Visual Evidence & Biometric Cropper Subsystem
Extracts customer facial photo, declaration signatures, and retailer verification stamps.
"""

from pathlib import Path
from typing import Dict, Tuple, Optional
import cv2
import numpy as np

from enterprise_kyc_extractor.config import AIRTEL_CAF_ROIS


class VisualEvidenceCropper:
    @classmethod
    def crop_roi(cls, image: np.ndarray, roi_name: str) -> Optional[np.ndarray]:
        coords = AIRTEL_CAF_ROIS.get(roi_name)
        if not coords or image is None:
            return None

        h, w = image.shape[:2]
        ymin, xmin, ymax, xmax = coords

        y1 = max(0, int(ymin * h))
        y2 = min(h, int(ymax * h))
        x1 = max(0, int(xmin * w))
        x2 = min(w, int(xmax * w))

        if y2 <= y1 or x2 <= x1:
            return None

        return image[y1:y2, x1:x2].copy()

    @classmethod
    def detect_blue_ink_stamp(cls, patch: np.ndarray, min_blue_ratio: float = 0.015) -> Tuple[bool, float]:
        """
        Detects blue rubber stamp ink or blue ballpoint pen ink using HSV color range.
        Standard for official retailer stamps and customer signatures in India.
        """
        if patch is None or patch.size == 0 or len(patch.shape) != 3:
            return False, 0.0

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        # Blue ink range in HSV
        lower_blue = np.array([90, 45, 45])
        upper_blue = np.array([135, 255, 255])

        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        blue_pixels = np.count_nonzero(mask)
        ratio = blue_pixels / float(mask.size)

        detected = ratio >= min_blue_ratio
        confidence = min(1.0, ratio / 0.08) if detected else 0.0
        return detected, round(confidence, 4)

    @classmethod
    def extract_and_save_all(
        cls,
        image: np.ndarray,
        output_dir: Path
    ) -> Dict[str, str]:
        """Crops all biometric and audit evidence and saves to output directory."""
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: Dict[str, str] = {}

        targets = {
            "customer_photo": "customer_photo.jpg",
            "customer_signature": "customer_signature.png",
            "retailer_stamp": "retailer_stamp.png",
            "employee_stamp": "employee_stamp.png",
        }

        for roi_key, filename in targets.items():
            patch = cls.crop_roi(image, roi_key)
            if patch is not None:
                file_path = output_dir / filename
                cv2.imwrite(str(file_path), patch)
                saved_paths[roi_key] = str(file_path)

        return saved_paths

