"""
Universal AI Document Intelligence Platform — Visual Evidence Cropper
Extracts candidate visual evidence region proposals:
  1. Colored Ink Stamps and Official Seals (Dynamic HSV masking: Blue, Red, Purple/Violet)
  2. Handwritten Signature Candidate Proposals (Stroke density + nearby text anchors)
  3. Customer Biometric Photo Candidate Proposals (Aspect ratio, edge variance, color entropy)
Strict Rules:
  - All outputs are candidate proposals, NOT verified identities or authenticity certifications.
  - No facial recognition or biometric attribute inference.
  - Cropped evidence is safely stored in storage/evidence/.
"""

import math
import uuid
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np

from preprocessing.models import PreprocessedDocumentPage
from ocr.models import OCRPageResult, OCRWord
from extraction.models import VisualEvidenceItem, EvidenceType
from configs.logging_config import logger
from configs.settings import settings


class VisualCropper:
    """
    Precision visual evidence extractor and region proposer.
    Isolates stamps, seals, signature regions, and photo candidates.
    Preserves spatial coordinates in both processed (300 DPI) and original spaces.
    """

    def __init__(
        self,
        output_storage_dir: Optional[Path] = None,
        min_stamp_area: int = 800,
        max_stamp_area: int = 150_000,
        signature_anchor_terms: Optional[List[str]] = None,
    ):
        self.output_dir = output_storage_dir or settings.EVIDENCE_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.min_stamp_area = min_stamp_area
        self.max_stamp_area = max_stamp_area
        self.signature_anchors = signature_anchor_terms or [
            "signature", "sign", "subscriber", "authorized", "signatory", "applicant"
        ]

        # Configurable HSV color ranges for official document stamp inks
        self.color_ranges = {
            "blue": [
                (np.array([95, 50, 50]), np.array([135, 255, 245])),
            ],
            "purple_violet": [
                (np.array([135, 45, 50]), np.array([165, 255, 245])),
            ],
            "red": [
                (np.array([0, 60, 50]), np.array([15, 255, 245])),
                (np.array([165, 60, 50]), np.array([180, 255, 245])),
            ],
        }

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

    def extract_visual_evidence(
        self,
        image_bgr: np.ndarray,
        ocr_result: Optional[OCRPageResult] = None,
        preprocessed_page: Optional[PreprocessedDocumentPage] = None,
        save_crops: bool = True,
    ) -> List[VisualEvidenceItem]:
        """
        Extract all visual evidence candidate proposals from image array.

        Args:
            image_bgr: Preprocessed 300 DPI image array in BGR color space.
            ocr_result: Optional OCRPageResult to anchor signatures and labels.
            preprocessed_page: PreprocessedDocumentPage for coordinate back-mapping.
            save_crops: Whether to crop and persist evidence files to storage/evidence/.

        Returns:
            List of VisualEvidenceItem candidate proposals.
        """
        if image_bgr is None or image_bgr.size == 0 or len(image_bgr.shape) != 3:
            return []

        evidence_items: List[VisualEvidenceItem] = []

        # 1. Detect Colored Stamps & Official Seals
        stamps = self._detect_stamps_and_seals(image_bgr, preprocessed_page, save_crops)
        evidence_items.extend(stamps)

        # 2. Propose Signature Candidates
        signatures = self._propose_signature_regions(image_bgr, ocr_result, preprocessed_page, save_crops)
        evidence_items.extend(signatures)

        # 3. Propose Photographic / ID Card Photo Candidates
        photos = self._propose_photo_regions(image_bgr, preprocessed_page, save_crops)
        evidence_items.extend(photos)

        return evidence_items

    def _detect_stamps_and_seals(
        self,
        image_bgr: np.ndarray,
        preprocessed_page: Optional[PreprocessedDocumentPage],
        save_crops: bool = True,
    ) -> List[VisualEvidenceItem]:
        """Detect circular, oval, and rectangular rubber stamp ink marks."""
        h, w = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        stamps: List[VisualEvidenceItem] = []
        item_idx = 1

        for color_name, ranges in self.color_ranges.items():
            combined_mask = np.zeros((h, w), dtype=np.uint8)
            for lower, upper in ranges:
                mask = cv2.inRange(hsv, lower, upper)
                combined_mask = cv2.bitwise_or(combined_mask, mask)

            # Close small gaps in stamp strokes
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            dilated = cv2.dilate(combined_mask, kernel, iterations=2)

            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for c in contours:
                x, y, bw, bh = cv2.boundingRect(c)
                area = float(bw * bh)

                # Filter noise and entire page
                if not (self.min_stamp_area <= area <= self.max_stamp_area):
                    continue

                aspect_ratio = float(bw) / float(bh)
                # Stamps are generally circular, square, or moderately oval
                if not (0.45 <= aspect_ratio <= 2.2):
                    continue

                # Ink density inside bounding box (avoid solid computer-generated color blocks)
                stamp_roi_mask = combined_mask[y:y + bh, x:x + bw]
                ink_pixel_count = np.count_nonzero(stamp_roi_mask > 0)
                ink_density = ink_pixel_count / area if area > 0 else 0.0

                # Stamp ink density is between 8% and 65% (strokes on white paper, not solid rectangle)
                if not (0.08 <= ink_density <= 0.65):
                    continue

                # Crop evidence
                crop_path = None
                if save_crops:
                    pad = 8
                    x0 = max(0, x - pad)
                    y0 = max(0, y - pad)
                    x1 = min(w, x + bw + pad)
                    y1 = min(h, y + bh + pad)
                    crop_img = image_bgr[y0:y1, x0:x1]
                    filename = f"evidence_stamp_{color_name}_{uuid.uuid4().hex[:6]}.png"
                    crop_path = self.output_dir / filename
                    cv2.imwrite(str(crop_path), crop_img)

                proc_bbox = (float(x), float(y), float(bw), float(bh))
                orig_bbox = self._map_bbox_safely(preprocessed_page, proc_bbox, (h, w))

                stamp_obj = VisualEvidenceItem(
                    evidence_id=f"stamp_{color_name}_{item_idx}",
                    evidence_type=EvidenceType.STAMP,
                    crop_path=crop_path,
                    color_family=color_name,
                    confidence=min(0.98, max(0.70, ink_density * 2.0 + 0.50)),
                    is_candidate_proposal=True,
                    bbox_processed=proc_bbox,
                    bbox_original=orig_bbox,
                )
                stamps.append(stamp_obj)
                item_idx += 1

        return stamps

    def _propose_signature_regions(
        self,
        image_bgr: np.ndarray,
        ocr_result: Optional[OCRPageResult],
        preprocessed_page: Optional[PreprocessedDocumentPage],
        save_crops: bool = True,
    ) -> List[VisualEvidenceItem]:
        """Propose signature candidate regions near text anchors or isolated stroke clusters."""
        if ocr_result is None or not ocr_result.words:
            return []

        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        # Threshold for dark strokes
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
        )

        signatures: List[VisualEvidenceItem] = []
        sig_idx = 1

        # Search for words matching signature anchors
        for word in ocr_result.words:
            w_text_clean = "".join(c for c in word.text.lower() if c.isalnum())
            if any(anchor in w_text_clean for anchor in self.signature_anchors):
                wx, wy, ww, wh = word.bbox_processed

                # Signature area is typically above or immediately below the text anchor
                # Check region directly above the anchor (common in Indian application forms)
                roi_h = int(wh * 3.5)
                roi_w = int(max(ww * 2.5, 180.0))
                roi_x0 = max(0, int(wx - (roi_w - ww) / 2.0))
                roi_y0 = max(0, int(wy - roi_h - 5))
                roi_x1 = min(w, roi_x0 + roi_w)
                roi_y1 = min(h, int(wy))

                if roi_y1 <= roi_y0 or roi_x1 <= roi_x0:
                    continue

                stroke_roi = thresh[roi_y0:roi_y1, roi_x0:roi_x1]
                stroke_pixels = np.count_nonzero(stroke_roi > 0)
                stroke_density = stroke_pixels / float((roi_x1 - roi_x0) * (roi_y1 - roi_y0))

                # Check if handwritten-like strokes exist (density between 2% and 25%)
                if 0.02 <= stroke_density <= 0.25:
                    crop_path = None
                    if save_crops:
                        crop_img = image_bgr[roi_y0:roi_y1, roi_x0:roi_x1]
                        filename = f"evidence_sig_proposal_{uuid.uuid4().hex[:6]}.png"
                        crop_path = self.output_dir / filename
                        cv2.imwrite(str(crop_path), crop_img)

                    proc_bbox = (float(roi_x0), float(roi_y0), float(roi_x1 - roi_x0), float(roi_y1 - roi_y0))
                    orig_bbox = self._map_bbox_safely(preprocessed_page, proc_bbox, (h, w))

                    sig_item = VisualEvidenceItem(
                        evidence_id=f"signature_proposal_{sig_idx}",
                        evidence_type=EvidenceType.SIGNATURE,
                        crop_path=crop_path,
                        confidence=0.82,
                        is_candidate_proposal=True,
                        nearby_label=word.text,
                        bbox_processed=proc_bbox,
                        bbox_original=orig_bbox,
                    )
                    signatures.append(sig_item)
                    sig_idx += 1

        return signatures

    def _propose_photo_regions(
        self,
        image_bgr: np.ndarray,
        preprocessed_page: Optional[PreprocessedDocumentPage],
        save_crops: bool = True,
    ) -> List[VisualEvidenceItem]:
        """Detect rectangular photographic regions (e.g. passport size photo box)."""
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        # Detect strong photographic edges
        edges = cv2.Canny(gray, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        photos: List[VisualEvidenceItem] = []
        photo_idx = 1

        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = float(bw * bh)

            # Photo size at 300 DPI: roughly 150x200 to 450x600 pixels (35x45 mm passport photo)
            if not (120 <= bw <= 550 and 150 <= bh <= 750 and 20_000 <= area <= 300_000):
                continue

            aspect_ratio = float(bw) / float(bh)
            # Portrait aspect ratio 3:4 or 4:5 (0.65 to 0.90)
            if not (0.60 <= aspect_ratio <= 0.92):
                continue

            # Check color standard deviation (photos have high RGB variance across channels)
            roi_bgr = image_bgr[y:y + bh, x:x + bw]
            std_color = np.std(roi_bgr)
            if std_color < 25.0:  # Flat colored box, not a photograph
                continue

            crop_path = None
            if save_crops:
                filename = f"evidence_photo_proposal_{uuid.uuid4().hex[:6]}.png"
                crop_path = self.output_dir / filename
                cv2.imwrite(str(crop_path), roi_bgr)

            proc_bbox = (float(x), float(y), float(bw), float(bh))
            orig_bbox = self._map_bbox_safely(preprocessed_page, proc_bbox, (h, w))

            photo_item = VisualEvidenceItem(
                evidence_id=f"photo_proposal_{photo_idx}",
                evidence_type=EvidenceType.PHOTO,
                crop_path=crop_path,
                confidence=0.85,
                is_candidate_proposal=True,
                bbox_processed=proc_bbox,
                bbox_original=orig_bbox,
            )
            photos.append(photo_item)
            photo_idx += 1

        return photos

