"""
DocuForge Enterprise Telecom KYC - Dynamic Anchor Alignment & Layout Subsystem
Phases Three & Six: Locates spatial landmark anchors on the document page (e.g. 'Father's Name',
'Name of Customer', 'Mobile Number', 'Address') and calculates dynamic affine/bounding box
offsets to align form fields regardless of scanner margins, DPI shifts, or layout variations.
"""

import cv2
import numpy as np
import pytesseract
import os
import re
from typing import Dict, Tuple, Optional, Any, List

from enterprise_kyc_extractor.config import AIRTEL_CAF_ROIS


class DocumentAnchorAligner:
    """
    Dynamically aligns document fields by finding structural text landmarks.
    Solves layout shifts between different CAF revisions and arbitrary scanner margins.
    """

    def __init__(self):
        if os.path.exists(r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
            pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    def detect_landmarks(self, image: np.ndarray) -> Dict[str, Tuple[float, float, float, float]]:
        """
        Scans downscaled image for key anchor words and returns their normalized coordinates:
        (ymin, xmin, ymax, xmax).
        """
        h, w = image.shape[:2]
        # Preserve sufficient resolution for landmark text detection (target dimension ~2400)
        scale = min(1.0, 2400.0 / max(h, w)) if max(h, w) > 2400 else 1.0
        if scale < 1.0:
            thumb = cv2.resize(image, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            thumb = image

        th_h, th_w = thumb.shape[:2]
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY) if len(thumb.shape) == 3 else thumb

        try:
            data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
        except Exception:
            return {}

        landmarks: Dict[str, Tuple[float, float, float, float]] = {}
        n_tokens = len(data["text"])

        for i in range(n_tokens):
            text = data["text"][i].strip().lower()
            if not text:
                continue

            top = data["top"][i] / float(th_h)
            left = data["left"][i] / float(th_w)
            width = data["width"][i] / float(th_w)
            height = data["height"][i] / float(th_h)
            box = (top, left, top + height, left + width)

            # Detect Father's Name anchor
            if "father" in text or "mother" in text:
                if "anchor_father" not in landmarks or top < landmarks["anchor_father"][0]:
                    landmarks["anchor_father"] = box

            # Detect Name anchor (typically around y=0.15 to 0.22)
            if "name" in text and 0.12 <= top <= 0.23:
                # Differentiate from father's name
                if "father" not in text and "mother" not in text:
                    if "anchor_name" not in landmarks or top < landmarks["anchor_name"][0]:
                        landmarks["anchor_name"] = box

            # Detect Mobile anchor (around y=0.08 to 0.18)
            if "mobile" in text and 0.06 <= top <= 0.20:
                if "anchor_mobile" not in landmarks:
                    landmarks["anchor_mobile"] = box

            # Detect Address anchor (around y=0.25 to 0.45)
            if "address" in text and 0.25 <= top <= 0.45:
                if "anchor_address" not in landmarks or top < landmarks["anchor_address"][0]:
                    landmarks["anchor_address"] = box

            # Detect Retailer / Distributor Stamp anchor (around y=0.70 to 0.95)
            if any(k in text for k in ["distributor", "retailer", "stamp", "signature"]) and top >= 0.70:
                if "anchor_pos" not in landmarks or top < landmarks["anchor_pos"][0]:
                    landmarks["anchor_pos"] = box

        return landmarks

    def calculate_aligned_rois(
        self,
        image: np.ndarray,
        base_rois: Dict[str, Tuple[float, float, float, float]]
    ) -> Dict[str, Tuple[float, float, float, float]]:
        """
        Dynamically adjusts base template ROIs based on detected landmarks.
        """
        landmarks = self.detect_landmarks(image)
        aligned = dict(base_rois)

        # 1. Adjust Subscriber Name and Father Name based on detected anchors
        if "anchor_father" in landmarks:
            f_ymin, f_xmin, f_ymax, f_xmax = landmarks["anchor_father"]
            # In 1316-style CAF layout, father's comb line is at y ~ f_ymin to f_ymin + 0.025
            aligned["father_name"] = (f_ymin - 0.005, 0.15, f_ymin + 0.025, 0.85)

        if "anchor_name" in landmarks:
            n_ymin, n_xmin, n_ymax, n_xmax = landmarks["anchor_name"]
            # Subscriber name line is at y ~ n_ymin to n_ymin + 0.025
            aligned["name_first"] = (n_ymin - 0.005, 0.15, n_ymin + 0.025, 0.85)
            aligned["customer_name_full"] = (n_ymin - 0.005, 0.15, n_ymin + 0.025, 0.85)

        # 2. Adjust Address based on anchor
        if "anchor_address" in landmarks:
            a_ymin, a_xmin, a_ymax, a_xmax = landmarks["anchor_address"]
            aligned["address_local"] = (a_ymin, 0.15, a_ymin + 0.075, 0.95)
            aligned["address_permanent"] = (a_ymin + 0.075, 0.15, a_ymin + 0.145, 0.95)

        # 3. Adjust POS / Retailer section if stamp anchor detected
        if "anchor_pos" in landmarks:
            p_ymin, p_xmin, p_ymax, p_xmax = landmarks["anchor_pos"]
            aligned["pos_retailer_name"] = (p_ymin, 0.50, min(1.0, p_ymin + 0.12), 0.98)
            aligned["distributor_stamp"] = (p_ymin, 0.50, min(1.0, p_ymin + 0.12), 0.98)

        return aligned
