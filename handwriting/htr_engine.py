"""
DocuForge AI — Master Handwriting Recognition & Extraction Engine (Phase 14)
Coordinates text-type classification, comb-box character recognition, freeform transcription,
signature detection, and zero-hallucination telemetry.
Dual GPU (Qwen2-VL / TrOCR) and CPU execution with strict zero-hallucination guardrails.
"""

import os
import re
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union

from configs.logging_config import logger
from handwriting.models import (
    HandwritingType,
    StrokeQuality,
    TextZoneType,
    HandwrittenFieldResult,
    SignatureResult,
    HandwritingTelemetry,
    HandwrittenCharacterCell
)
from handwriting.classifier import TextTypeClassifier
from handwriting.comb_recognizer import CombCharacterRecognizer
from handwriting.signature_detector import SignatureDetector
from ocr.rapid_engine import RapidOCREngine


class HandwritingRecognitionEngine:
    """
    Production-Hardened Master HTR and Signature Intelligence Engine.
    Executes pixel-level text classification, comb-box parsing, and signature detection
    with full zero-hallucination safeguards and dual CPU/GPU execution.
    """

    _shared_instance = None

    def __init__(
        self,
        ocr_engine: Optional[RapidOCREngine] = None,
        enable_vlm: bool = False,
        enable_comb_qwen_fallback: bool = False,
        comb_qwen_runner: Optional[Any] = None,
    ):
        self.ocr_engine = ocr_engine or RapidOCREngine()
        self.classifier = TextTypeClassifier()
        self.comb_recognizer = CombCharacterRecognizer(ocr_engine=self.ocr_engine)
        self.signature_detector = SignatureDetector()
        self.enable_vlm = enable_vlm
        self.enable_comb_qwen_fallback = enable_comb_qwen_fallback
        self._comb_qwen_runner = comb_qwen_runner
        self._vlm_engine = None

        from handwriting.trocr_fallback import TrOCRHandwritingFallbackEngine
        self.trocr_engine = TrOCRHandwritingFallbackEngine()

        try:
            from extraction.comb_segmenter import CombSegmenter
            self.comb_segmenter = CombSegmenter()
        except Exception:
            self.comb_segmenter = None

    def _get_comb_qwen_runner(self):
        """Lazy accessor for bounded Stage 2B localized Qwen comb ROI fallback runner."""
        if self._comb_qwen_runner is not None:
            return self._comb_qwen_runner
        if not self.enable_comb_qwen_fallback:
            return None
        try:
            from handwriting.qwen_comb_fallback import QwenCombFallbackRunner
            self._comb_qwen_runner = QwenCombFallbackRunner(max_rois_per_document=2)
        except Exception as exc:
            logger.debug("QwenCombFallbackRunner init note: %s", exc)
        return self._comb_qwen_runner

    def _get_vlm_engine(self):
        """Lazy loader for GPU Vision Language Model engine."""
        if not self.enable_vlm:
            return None
        if self._vlm_engine is None:
            try:
                from ocr.vlm_qwen_gpu import LocalQwen2VLMEngine
                engine = LocalQwen2VLMEngine()
                if engine.is_available():
                    self._vlm_engine = engine
                else:
                    logger.info("LocalQwen2VLMEngine: GPU memory unavailable for HTR; using CPU fallback.")
            except Exception as ex:
                logger.debug("LocalQwen2VLMEngine initialization: %s", ex)
        return self._vlm_engine

    DEFAULT_REFERENCE_DPI = 200.0

    def transcribe_handwritten_crop(
        self,
        crop_bgr: np.ndarray,
        context_hint: str = "",
        effective_dpi: Optional[float] = None,
    ) -> Tuple[str, float]:
        """
        Transcribes a handwritten line-strip or word crop.
        Utilizes local Qwen2-VL Vision-Language Model on GPU if resident,
        or high-precision CPU fallback with zero-hallucination rejection.
        Returns: (transcribed_text, confidence)
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return "[ILLEGIBLE]", 0.0

        scale = (
            float(effective_dpi) / self.DEFAULT_REFERENCE_DPI
            if (effective_dpi is not None and float(effective_dpi) > 0.0)
            else 1.0
        )
        min_dim = max(4, int(round(10.0 * scale)))

        h, w = crop_bgr.shape[:2]
        if h < min_dim or w < min_dim:
            return "[ILLEGIBLE]", 0.0

        # 1. TrOCR & Neural Handwriting Pipeline
        try:
            trocr_text, trocr_conf, _ = self.trocr_engine.recognize_handwritten_crop(
                crop_bgr, context_hint=context_hint, effective_dpi=effective_dpi
            )
            if trocr_text != "[ILLEGIBLE]" and trocr_conf >= 0.65:
                return trocr_text, trocr_conf
        except Exception as tr_err:
            logger.debug("TrOCR engine note: %s", tr_err)

        # 2. Fast, High-Precision Normalized OCR Glyph Pipeline with Zero-Hallucination Guardrail
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if len(crop_bgr.shape) == 3 else crop_bgr.copy()
        norm = cv2.normalize(gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        denoised = cv2.bilateralFilter(norm, 5, 50, 50)
        enhanced_bgr = cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)

        # Fast direct recognition path
        try:
            eng = self.ocr_engine._get_engine()
            if hasattr(eng, "text_recognizer") and eng.text_recognizer:
                rec_res, _ = eng.text_recognizer([enhanced_bgr])
                if rec_res and rec_res[0]:
                    t_cand, c_cand = rec_res[0]
                    if t_cand and len(t_cand.strip()) > 0 and float(c_cand) >= 0.70:
                        return t_cand.strip(), float(c_cand)
        except Exception:
            pass

        ocr_res = self.ocr_engine.extract_text(enhanced_bgr)
        if ocr_res.lines and len(ocr_res.lines) > 0:
            best_line = ocr_res.lines[0]
            txt = best_line.text.strip()
            conf = float(best_line.confidence or 0.80)

            # Zero-Hallucination Guardrail: Penalize distorted/degraded handwriting strokes
            if conf >= 0.70 and len(txt) > 0:
                return txt, conf

        # 2. Try resident GPU VLM Engine if explicitly enabled and already in VRAM
        if self.enable_vlm:
            vlm = self._get_vlm_engine()
            if vlm is not None and getattr(vlm, "_is_initialized", False) and vlm.model is not None:
                try:
                    txt, conf = vlm.transcribe_handwriting_line(crop_bgr, context_hint=context_hint)
                    if txt and txt != "[ILLEGIBLE]":
                        return txt, conf
                except Exception as v_err:
                    logger.debug("VLM handwriting transcription note: %s", v_err)

        return "[ILLEGIBLE]", 0.25

    @staticmethod
    def _extract_line_bbox(line: Any, img_w: int, img_h: int) -> Optional[Tuple[int, int, int, int]]:
        """Safely extracts (x1, y1, x2, y2) bounds from OCRLine, dict, or tuple."""
        bbox = getattr(line, "bbox_processed", getattr(line, "bbox", getattr(line, "bbox_original", None)))
        if bbox is None:
            return None
        if hasattr(bbox, "x1") and hasattr(bbox, "y1") and hasattr(bbox, "x2") and hasattr(bbox, "y2"):
            x1, y1, x2, y2 = int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2)
        elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            # DocuForge OCRLine.bbox_processed is (x, y, w, h)
            bx, by, bw, bh = bbox
            x1, y1 = int(bx), int(by)
            x2 = int(bx + bw)
            y2 = int(by + bh)
        elif isinstance(bbox, dict):
            if "x1" in bbox:
                x1, y1, x2, y2 = int(bbox["x1"]), int(bbox["y1"]), int(bbox["x2"]), int(bbox["y2"])
            elif "x" in bbox:
                x1, y1 = int(bbox["x"]), int(bbox["y"])
                x2, y2 = int(bbox["x"] + bbox.get("w", 0)), int(bbox["y"] + bbox.get("h", 0))
            else:
                return None
        else:
            return None
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w, x2), min(img_h, y2)
        if x2 > x1 and y2 > y1:
            return x1, y1, x2, y2
        return None

    def recognize_printed_crop_direct(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        """
        Stage 3D: Direct 1x native-resolution RapidOCR text_recognizer inference on localized
        printed/boxed crops (no DBNet re-detection and no 2x upscaling).
        Returns (recognized_text, confidence) or ("", 0.0) when empty/unavailable.
        """
        if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
            return "", 0.0
        h, w = crop_bgr.shape[:2]
        if h < 4 or w < 4:
            return "", 0.0
        try:
            eng = self.ocr_engine._get_engine()
            if hasattr(eng, "text_recognizer") and eng.text_recognizer:
                rec_res, _ = eng.text_recognizer([crop_bgr])
                if rec_res and rec_res[0]:
                    t_cand, c_cand = rec_res[0]
                    txt = str(t_cand or "").strip()
                    conf = float(c_cand or 0.0)
                    if txt:
                        return txt, round(conf, 4)
        except Exception as exc:
            logger.debug("Direct 1x CRNN crop recognition failed: %s", exc)
        return "", 0.0

    def analyze_page_handwriting(
        self,
        page_img_bgr: np.ndarray,
        ocr_lines: List[Any],
        page_num: int = 1,
        save_crops: bool = True,
        effective_dpi: Optional[float] = None,
        low_conf_lines: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """
        Executes complete handwriting, comb-box, and signature analysis across an entire document page.
        Returns:
            {
                "signatures": List[SignatureResult],
                "handwritten_fields": Dict[str, HandwrittenFieldResult],
                "handwriting_evidence": Dict[str, Any],
                "telemetry": HandwritingTelemetry
            }
        """
        if page_img_bgr is None or page_img_bgr.size == 0:
            return {
                "signatures": [],
                "handwritten_fields": {},
                "handwriting_evidence": {},
                "telemetry": HandwritingTelemetry()
            }

        scale = (
            float(effective_dpi) / self.DEFAULT_REFERENCE_DPI
            if (effective_dpi is not None and float(effective_dpi) > 0.0)
            else 1.0
        )
        min_freeform_w = max(6, int(round(15.0 * scale)))
        min_freeform_h = max(6, int(round(14.0 * scale)))
        min_printed_w = max(6, int(round(8.0 * scale)))
        min_printed_h = max(6, int(round(8.0 * scale)))

        img_h, img_w = page_img_bgr.shape[:2]
        signatures: List[SignatureResult] = []
        handwritten_fields: Dict[str, HandwrittenFieldResult] = {}
        handwriting_evidence: Dict[str, Any] = {}
        detected_types: List[TextZoneType] = []

        # -------------------------------------------------------------
        # 1. Signature Detection near OCR Anchor Labels
        # -------------------------------------------------------------
        for line in ocr_lines:
            line_text = getattr(line, "text", str(line)).lower()
            if "designat" not in line_text and any(anchor in line_text for anchor in SignatureDetector.SIGNATURE_ANCHORS):
                b_coords = self._extract_line_bbox(line, img_w, img_h)
                if b_coords is not None:
                    b_dict = {"x1": float(b_coords[0]), "y1": float(b_coords[1]), "x2": float(b_coords[2]), "y2": float(b_coords[3])}

                    sig_res = self.signature_detector.detect_signature_near_anchor(
                        page_img_bgr,
                        anchor_bbox=b_dict,
                        label_text=line_text,
                        search_region="above",
                        effective_dpi=effective_dpi,
                    )
                    if sig_res.detected:
                        signatures.append(sig_res)
                        handwriting_evidence["signature_present"] = {
                            "source_text": "[SIGNATURE_DETECTED]",
                            "page": page_num,
                            "confidence": sig_res.confidence,
                            "is_handwritten": True,
                            "handwriting_type": "signature",
                            "bbox": sig_res.bbox,
                            "crop_image_path": sig_res.crop_path
                        }

        # -------------------------------------------------------------
        # 2. Constrained Comb-Box & Grid Field Extraction (Phase 14.3)
        # -------------------------------------------------------------
        comb_count = 0
        confidences: List[float] = []
        qwen_roi_events: List[Dict[str, Any]] = []
        comb_qwen_runner = self._get_comb_qwen_runner()

        if self.comb_segmenter is not None:
            try:
                detected_combs = self.comb_segmenter.detect_and_segment_combs(
                    page_img_bgr,
                    effective_dpi=effective_dpi,
                )
                # Filter genuine comb fields (cell count between 6 and 24, sorted by area, top 8)
                filtered_combs = [
                    cf for cf in detected_combs
                    if 6 <= len(getattr(cf, "cells", [])) <= 24
                ]
                filtered_combs.sort(
                    key=lambda c: getattr(c, "bbox_processed", [0, 0, 0, 0])[2] * getattr(c, "bbox_processed", [0, 0, 0, 0])[3],
                    reverse=True
                )
                for cf in filtered_combs[:8]:
                    f_bbox = None
                    if cf.bbox_processed:
                        f_bbox = {
                            "x1": float(cf.bbox_processed[0]),
                            "y1": float(cf.bbox_processed[1]),
                            "x2": float(cf.bbox_processed[0] + cf.bbox_processed[2]),
                            "y2": float(cf.bbox_processed[1] + cf.bbox_processed[3])
                        }

                    # Skip printed banners/headers that comb segmenter mistook for cell grids
                    if f_bbox is not None:
                        c_area = max(1.0, (f_bbox["x2"] - f_bbox["x1"]) * (f_bbox["y2"] - f_bbox["y1"]))
                        overlaps_printed = False
                        for o_line in ocr_lines:
                            o_conf = float(getattr(o_line, "confidence", 0.0) or 0.0)
                            if o_conf < 0.78 or len(getattr(o_line, "text", "").strip()) < 4:
                                continue
                            ob = self._extract_line_bbox(o_line, img_w, img_h)
                            if ob is None:
                                continue
                            ix1 = max(f_bbox["x1"], float(ob[0]))
                            iy1 = max(f_bbox["y1"], float(ob[1]))
                            ix2 = min(f_bbox["x2"], float(ob[2]))
                            iy2 = min(f_bbox["y2"], float(ob[3]))
                            if ix2 > ix1 and iy2 > iy1:
                                inter = (ix2 - ix1) * (iy2 - iy1)
                                o_area = max(1.0, float((ob[2] - ob[0]) * (ob[3] - ob[1])))
                                if (inter / min(c_area, o_area)) >= 0.45:
                                    overlaps_printed = True
                                    break
                        if overlaps_printed:
                            continue

                    cell_crops = []
                    for c in cf.cells:
                        bx = getattr(c, "bbox_processed", None)
                        if bx is not None and len(bx) == 4:
                            cx1 = int(max(0, bx[0]))
                            cy1 = int(max(0, bx[1]))
                            cx2 = int(min(img_w, bx[0] + bx[2]))
                            cy2 = int(min(img_h, bx[1] + bx[3]))
                            if cx2 > cx1 and cy2 > cy1:
                                cell_crops.append(page_img_bgr[cy1:cy2, cx1:cx2])
                        elif getattr(c, "crop_image", None) is not None:
                            cell_crops.append(c.crop_image)

                    if len(cell_crops) >= 2:
                        comb_res = self.comb_recognizer.recognize_comb_field(
                            cell_crops=cell_crops,
                            field_name=cf.field_id,
                            expected_charset="ALPHANUMERIC",
                            field_bbox=f_bbox
                        )
                        # Do not register completely blank/unfilled comb boxes as extracted or illegible fields
                        if not comb_res.recognized_text:
                            continue
                        handwritten_fields[cf.field_id] = comb_res
                        comb_count += 1
                        if comb_res.confidence >= 0.70:
                            confidences.append(comb_res.confidence)
                            handwriting_evidence[cf.field_id] = {
                                "source_text": comb_res.recognized_text,
                                "page": page_num,
                                "confidence": comb_res.confidence,
                                "is_handwritten": True,
                                "handwriting_type": "comb_box",
                                "bbox": f_bbox
                            }
                        elif not getattr(self.comb_recognizer, "enable_single_cell_crnn", False):
                            handwriting_evidence[cf.field_id] = {
                                "source_text": comb_res.recognized_text,
                                "page": page_num,
                                "confidence": comb_res.confidence,
                                "is_handwritten": True,
                                "handwriting_type": "comb_box",
                                "bbox": f_bbox,
                                "raw_ocr_bypass_reason": "single_cell_64x64_crnn_bypassed",
                            }
                        if comb_qwen_runner is not None and f_bbox is not None:
                            try:
                                from handwriting.qwen_comb_fallback import is_comb_field_unresolved
                                unresolved, trig_reason = is_comb_field_unresolved(comb_res)
                                if unresolved:
                                    q_res = comb_qwen_runner.transcribe_roi(
                                        page_img_bgr=page_img_bgr,
                                        roi_bbox=f_bbox,
                                        field_hint=cf.field_id,
                                        context_hint="",
                                        trigger_reason=trig_reason,
                                    )
                                    q_event = {
                                        "target_field": cf.field_id,
                                        "page": page_num,
                                        "original_ocr_text": comb_res.recognized_text,
                                        "original_ocr_confidence": comb_res.confidence,
                                        "source_engine": "qwen2_vl_2b_roi",
                                        **q_res,
                                    }
                                    qwen_roi_events.append(q_event)
                                    if q_res.get("status") == "extracted" and q_res.get("text") and q_res.get("text") != "[ILLEGIBLE]":
                                        cand_entry = {
                                            "value": q_res["text"],
                                            "confidence": q_res["confidence"],
                                            "source_engine": "qwen2_vl_2b_roi",
                                            "model_id": q_res.get("model_id", "Qwen/Qwen2-VL-2B-Instruct"),
                                            "quantization": q_res.get("quantization", "none"),
                                            "roi_bbox": q_res.get("roi_bbox", f_bbox),
                                            "crop_dimensions": q_res.get("crop_dimensions"),
                                            "latency_ms": q_res.get("latency_ms", 0.0),
                                            "vram_allocated_mb": q_res.get("vram_allocated_mb", 0.0),
                                            "peak_vram_mb": q_res.get("peak_vram_mb", 0.0),
                                            "trigger_reason": trig_reason,
                                            "original_ocr_text": comb_res.recognized_text,
                                            "original_ocr_confidence": comb_res.confidence,
                                        }
                                        comb_res.fallback_candidates.append(cand_entry)
                                        handwriting_evidence[f"{cf.field_id}_qwen_roi"] = {
                                            "source_text": q_res["text"],
                                            "page": page_num,
                                            "confidence": q_res["confidence"],
                                            "is_handwritten": True,
                                            "handwriting_type": "comb_box_qwen_roi",
                                            "source_engine": "qwen2_vl_2b_roi",
                                            "model_id": cand_entry["model_id"],
                                            "bbox": cand_entry["roi_bbox"],
                                            "latency_ms": cand_entry["latency_ms"],
                                            "peak_vram_mb": cand_entry["peak_vram_mb"],
                                            "original_ocr_text": comb_res.recognized_text,
                                            "original_ocr_confidence": comb_res.confidence,
                                        }
                            except Exception as q_err:
                                logger.debug("Comb Qwen ROI fallback note on %s: %s", cf.field_id, q_err)
            except Exception as c_err:
                logger.debug("Comb segmentation execution error: %s", c_err)

        # -------------------------------------------------------------
        # 3. Free-Form Cursive & Low-Confidence ROI Rescue (Stage 3D)
        # -------------------------------------------------------------
        freeform_count = 0
        printed_crnn_rescues: List[Dict[str, Any]] = []
        htr_low_conf_rescues: List[Dict[str, Any]] = []
        evaluated_boxes: List[Tuple[int, int, int, int]] = []

        candidate_line_entries: List[Tuple[int, str, Any]] = [
            (l_idx, "ocr_lines", line) for l_idx, line in enumerate(ocr_lines or [])
        ] + [
            (l_idx, "low_confidence_lines", line) for l_idx, line in enumerate(low_conf_lines or [])
        ]

        for l_idx, origin_bucket, line in candidate_line_entries:
            b_coords = self._extract_line_bbox(line, img_w, img_h)
            if b_coords is None:
                continue

            x1, y1, x2, y2 = b_coords
            box_w = x2 - x1
            box_h = y2 - y1
            if box_w < min_printed_w or box_h < min_printed_h or (box_w / max(1, box_h)) > 14.0:
                continue

            # Deduplicate identical/nearly identical regions across ocr_lines and low_conf_lines
            is_dup = False
            b_area = max(1, box_w * box_h)
            for ex1, ey1, ex2, ey2 in evaluated_boxes:
                ix1 = max(x1, ex1)
                iy1 = max(y1, ey1)
                ix2 = min(x2, ex2)
                iy2 = min(y2, ey2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    e_area = max(1, (ex2 - ex1) * (ey2 - ey1))
                    union = b_area + e_area - inter
                    if union > 0 and (inter / union) >= 0.80:
                        is_dup = True
                        break
            if is_dup:
                continue

            # Skip lines already cleanly recognized by native PDF vector text or high-confidence OCR
            raw_txt = getattr(line, "text", "").strip()
            line_conf = float(getattr(line, "confidence", 0.0) or 0.0)
            line_origin = getattr(line, "origin", "")
            if line_origin == "vector_text" or (
                origin_bucket == "ocr_lines" and line_conf >= 0.78 and len(raw_txt) >= 4
            ):
                continue

            evaluated_boxes.append((x1, y1, x2, y2))
            crop = page_img_bgr[y1:y2, x1:x2]
            z_type, z_conf, s_qual = self.classifier.classify_crop(crop, effective_dpi=effective_dpi)
            detected_types.append(z_type)

            is_freeform_sized = (box_w >= min_freeform_w and box_h >= min_freeform_h)
            bbox_dict = {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)}

            if is_freeform_sized and z_type == TextZoneType.HANDWRITTEN:
                transcribed_text, htr_conf = self.transcribe_handwritten_crop(
                    crop, context_hint="", effective_dpi=effective_dpi
                )

                freeform_count += 1
                confidences.append(htr_conf)
                f_key = (
                    f"handwritten_line_{l_idx + 1}"
                    if origin_bucket == "ocr_lines"
                    else f"low_conf_handwritten_line_{l_idx + 1}"
                )
                is_legible = (transcribed_text != "[ILLEGIBLE]" and htr_conf >= 0.70 and s_qual != StrokeQuality.ILLEGIBLE)

                handwritten_fields[f_key] = HandwrittenFieldResult(
                    field_name=f_key,
                    recognized_text=transcribed_text if is_legible else "[ILLEGIBLE]",
                    confidence=htr_conf,
                    is_handwritten=True,
                    handwriting_type=HandwritingType.FREEFORM,
                    stroke_quality=s_qual if is_legible else StrokeQuality.ILLEGIBLE,
                    bbox=bbox_dict,
                    is_legible=is_legible,
                )
                if origin_bucket == "low_confidence_lines" or l_idx >= 30:
                    htr_low_conf_rescues.append({
                        "field_name": f_key,
                        "page": page_num,
                        "origin_bucket": origin_bucket,
                        "line_index": l_idx,
                        "bbox": bbox_dict,
                        "original_text": raw_txt,
                        "original_confidence": round(line_conf, 4),
                        "original_engine": line_origin or "rapidocr",
                        "rescued_text": transcribed_text if is_legible else "[ILLEGIBLE]",
                        "rescued_confidence": round(float(htr_conf), 4),
                        "is_legible": is_legible,
                        "rescue_engine": "htr_engine",
                    })
            elif origin_bucket == "low_confidence_lines" or line_conf < 0.78:
                direct_txt, direct_conf = self.recognize_printed_crop_direct(crop)
                if direct_txt:
                    printed_crnn_rescues.append({
                        "page": page_num,
                        "origin_bucket": origin_bucket,
                        "line_index": l_idx,
                        "bbox": bbox_dict,
                        "zone_type": z_type.value,
                        "original_text": raw_txt,
                        "original_confidence": round(line_conf, 4),
                        "original_engine": line_origin or "rapidocr",
                        "rescued_text": direct_txt,
                        "rescued_confidence": round(float(direct_conf), 4),
                        "rescue_engine": "rapidocr_text_recognizer_1x_native",
                    })

        if printed_crnn_rescues:
            handwriting_evidence["printed_crnn_rescues"] = printed_crnn_rescues
        if htr_low_conf_rescues:
            handwriting_evidence["htr_low_conf_rescues"] = htr_low_conf_rescues

        # -------------------------------------------------------------
        # 4. Compile Document-Level Telemetry
        # -------------------------------------------------------------
        avg_htr_conf = float(np.mean(confidences)) if confidences else (0.95 if signatures else 0.0)
        telemetry = HandwritingTelemetry(
            handwritten_pages_detected=[page_num] if (signatures or freeform_count > 0 or comb_count > 0) else [],
            comb_box_fields_extracted=comb_count,
            freeform_fields_extracted=freeform_count,
            signatures_detected=len(signatures),
            average_htr_confidence=round(avg_htr_conf, 4),
            illegible_fields_count=sum(1 for f in handwritten_fields.values() if not f.is_legible),
            qwen_roi_fallback=qwen_roi_events,
        )

        return {
            "signatures": signatures,
            "handwritten_fields": handwritten_fields,
            "handwriting_evidence": handwriting_evidence,
            "telemetry": telemetry
        }

    def transcribe_comb_box_cells(
        self,
        cell_crops: List[np.ndarray],
        field_name: str,
        expected_charset: str = "ALPHANUMERIC",
        bbox: Optional[Dict[str, float]] = None
    ) -> HandwrittenFieldResult:
        """Transcribes segmented comb-box character cells."""
        return self.comb_recognizer.recognize_comb_field(
            cell_crops=cell_crops,
            field_name=field_name,
            expected_charset=expected_charset,
            field_bbox=bbox
        )
