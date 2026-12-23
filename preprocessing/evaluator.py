"""
Universal AI Document Intelligence Platform — Visual Preprocessing Evaluator & Debugging Utility
Generates comparative visual inspection reports, JSON quality audits, and side-by-side
rendering artifacts for developer inspection and Streamlit workstation views.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
import cv2
import numpy as np

from preprocessing.models import PreprocessedDocumentPage
from configs.logging_config import logger


class PreprocessingEvaluator:
    """
    Developer diagnostics and quality benchmark reporter.
    Exports side-by-side comparison images and structured quality comparison JSON audits.
    """

    @staticmethod
    def generate_side_by_side_comparison(
        page: PreprocessedDocumentPage,
        output_path: Optional[Path] = None,
    ) -> Path:
        """
        Creates a side-by-side comparison image: [Original] | [Processed]
        with embedded text annotations showing quality metrics.
        """
        orig = cv2.imread(str(page.original_image_path))
        proc = cv2.imread(str(page.processed_image_path))

        if orig is None or proc is None:
            raise ValueError("Failed to read original or processed image for visual comparison")

        # Normalize heights for side-by-side concatenation
        target_h = 800
        scale_orig = target_h / float(orig.shape[0])
        w_orig = int(round(orig.shape[1] * scale_orig))
        resized_orig = cv2.resize(orig, (w_orig, target_h), interpolation=cv2.INTER_AREA)

        scale_proc = target_h / float(proc.shape[0])
        w_proc = int(round(proc.shape[1] * scale_proc))
        resized_proc = cv2.resize(proc, (w_proc, target_h), interpolation=cv2.INTER_AREA)

        # Ensure both are 3-channel BGR for concatenation
        if len(resized_proc.shape) == 2:
            resized_proc = cv2.cvtColor(resized_proc, cv2.COLOR_GRAY2BGR)

        # Header banner height
        banner_h = 60
        total_w = w_orig + w_proc + 10  # 10px divider
        canvas = np.full((target_h + banner_h, total_w, 3), 245, dtype=np.uint8)

        # Place images
        canvas[banner_h:, :w_orig] = resized_orig
        canvas[banner_h:, w_orig + 10:total_w] = resized_proc

        # Draw divider
        canvas[banner_h:, w_orig:w_orig + 10] = (200, 200, 200)

        # Annotations on banner
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_orig = f"ORIGINAL (Score: {page.initial_quality.composite_score:.1f})"
        cv2.putText(canvas, text_orig, (20, 38), font, 0.7, (40, 40, 40), 2, cv2.LINE_AA)

        text_proc = f"PROCESSED [{page.applied_profile.value}] (Score: {page.final_quality.composite_score:.1f})"
        cv2.putText(canvas, text_proc, (w_orig + 30, 38), font, 0.7, (0, 120, 0), 2, cv2.LINE_AA)

        dest_path = output_path or (page.processed_image_path.parent / f"comparison_page_{page.page_number}.png")
        cv2.imwrite(str(dest_path), canvas)
        logger.info("Saved visual preprocessing comparison to %s", dest_path)
        return dest_path

    @staticmethod
    def export_quality_audit_json(
        page: PreprocessedDocumentPage,
        output_path: Optional[Path] = None,
    ) -> Path:
        """
        Exports machine-readable transformation and quality metrics JSON report.
        """
        report_data = {
            "page_number": page.page_number,
            "original_image": str(page.original_image_path),
            "processed_image": str(page.processed_image_path),
            "applied_profile": page.applied_profile.value,
            "is_color_preserved": page.is_color_preserved,
            "export_dpi": page.export_dpi,
            "processing_latency_ms": page.processing_latency_ms,
            "initial_quality": page.initial_quality.model_dump(),
            "final_quality": page.final_quality.model_dump(),
            "quality_gain": round(page.final_quality.composite_score - page.initial_quality.composite_score, 2),
            "transformation_count": len(page.transformation_history),
            "transformation_history": [t.model_dump() for t in page.transformation_history],
            "candidate_count": len(page.candidate_images),
            "candidates": {k: str(v) for k, v in page.candidate_images.items()},
        }

        dest_path = output_path or (page.processed_image_path.parent / f"audit_page_{page.page_number}.json")
        with open(dest_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)

        logger.info("Exported preprocessing quality audit to %s", dest_path)
        return dest_path
