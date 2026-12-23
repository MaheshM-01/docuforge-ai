"""
DocuForge AI - Master Document Intelligence Pipeline Orchestrator
Coordinates Triage -> Preprocessing -> OCR/Vector -> Layout -> NLP -> Healing -> Table -> Export.
"""

import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Union
import numpy as np

from app.config import settings
from app.models.document import (
    DocumentClassification,
    DocumentTriageResult,
    BoundingBox,
    OCRLine,
    TableData,
    ExtractedEntity,
    KeyValueAssociation,
    HealingRecord,
    PageResult,
    PipelineResult,
)
from app.core.triage import DocumentTriageEngine
from app.core.preprocessing import ImagePreprocessor
from app.core.pdf_engine import PDFIntelligenceEngine
from app.core.ocr_engine import get_ocr_engine
from app.core.layout_engine import SpatialLayoutEngine
from app.core.nlp_engine import DocumentNLPEngine
from app.core.sequence_healer import SequenceHealerEngine
from app.core.table_engine import TableExtractionEngine
from app.core.exporter import UniversalDocumentExporter

logger = logging.getLogger("DocuForge.Pipeline")


class DocuForgePipeline:
    def __init__(self):
        self.triage_engine = DocumentTriageEngine()
        self.preprocessor = ImagePreprocessor()
        self.pdf_engine = PDFIntelligenceEngine(dpi=settings.PREPROCESS_TARGET_DPI)
        self.ocr_engine = get_ocr_engine()
        self.layout_engine = SpatialLayoutEngine()
        self.nlp_engine = DocumentNLPEngine()
        self.healer_engine = SequenceHealerEngine()
        self.table_engine = TableExtractionEngine()

    def process(self, file_path: Union[str, Path]) -> PipelineResult:
        start_time = time.perf_counter()
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        filename = path.name
        pipeline_steps: List[str] = []
        warnings: List[str] = []
        all_healing_records: List[HealingRecord] = []

        logger.info(f"==> Initiating DocuForge Pipeline for: {filename}")

        # -------------------------------------------------------------
        # 1. Document Triage
        # -------------------------------------------------------------
        triage = self.triage_engine.analyze(path)
        pipeline_steps.append(f"triage:{triage.doc_type.value}")
        logger.info(f"Triage Result: type={triage.doc_type.value}, pages={triage.page_count}, needs_ocr={triage.needs_ocr}")

        raw_pages_lines: List[List[OCRLine]] = []
        page_dimensions: List[tuple] = []
        is_pdf = path.suffix.lower() == ".pdf"

        # -------------------------------------------------------------
        # 2 & 3. Text Acquisition (Vector Layer vs OCR Engine)
        # -------------------------------------------------------------
        if is_pdf:
            for p_num in range(1, triage.page_count + 1):
                w, h = self.pdf_engine.get_page_dimensions(str(path), p_num)
                page_dimensions.append((w, h))

                if not triage.needs_ocr:
                    # Digital PDF: extract vector text layer
                    lines = self.pdf_engine.extract_vector_text(str(path), p_num)
                    raw_pages_lines.append(lines)
                else:
                    # Scanned or Hybrid PDF: preserve native 1:1 raster when present before fallback rendering
                    img = None
                    try:
                        import fitz
                        from extraction.pdf_raster_utils import try_extract_native_1to1_raster
                        with fitz.open(str(path)) as _pdoc:
                            img, _ = try_extract_native_1to1_raster(_pdoc, _pdoc[p_num - 1])
                    except Exception:
                        img = None
                    if img is None:
                        img = self.pdf_engine.render_page_to_numpy(str(path), p_num)
                    if triage.needs_preprocessing:
                        img, prep_steps = self.preprocessor.process(img)
                        for s in prep_steps:
                            if s not in pipeline_steps:
                                pipeline_steps.append(f"preprocess:{s}")
                    lines = self.ocr_engine.recognize(img, page_num=p_num)
                    raw_pages_lines.append(lines)
            pipeline_steps.append("vector_extract" if not triage.needs_ocr else "ocr_render")
        else:
            # Pure Raster Image
            import cv2
            img = cv2.imread(str(path))
            if img is None:
                raise ValueError(f"OpenCV could not load image: {path}")
            h, w = img.shape[:2]
            page_dimensions.append((float(w), float(h)))

            if triage.needs_preprocessing:
                img, prep_steps = self.preprocessor.process(img)
                for s in prep_steps:
                    pipeline_steps.append(f"preprocess:{s}")

            lines = self.ocr_engine.recognize(img, page_num=1)
            raw_pages_lines.append(lines)
            pipeline_steps.append("ocr_raster")

        # -------------------------------------------------------------
        # 4. Self-Healing & De-duplication (Within Pages)
        # -------------------------------------------------------------
        healed_pages_lines: List[List[OCRLine]] = []
        for p_lines in raw_pages_lines:
            cleaned_lines, h_records = self.healer_engine.heal_lines(p_lines)
            all_healing_records.extend(h_records)
            healed_pages_lines.append(cleaned_lines)

        # Cross-Page Split Healing
        healed_pages_lines, cross_records = self.healer_engine.heal_cross_page_splits(healed_pages_lines)
        all_healing_records.extend(cross_records)
        pipeline_steps.append(f"self_healing:{len(all_healing_records)}_ops")

        # -------------------------------------------------------------
        # 5. Spatial Layout & Reading-Order Sorting
        # -------------------------------------------------------------
        ordered_pages_lines: List[List[OCRLine]] = []
        for p_lines in healed_pages_lines:
            ordered = self.layout_engine.sort_reading_order(p_lines)
            ordered_pages_lines.append(ordered)
        pipeline_steps.append("spatial_layout_xycut")

        # -------------------------------------------------------------
        # 6. Table Extraction
        # -------------------------------------------------------------
        all_tables: List[TableData] = []
        if triage.needs_table_extraction:
            for p_idx, p_lines in enumerate(ordered_pages_lines):
                p_num = p_idx + 1
                page_tables: List[TableData] = []
                if is_pdf and not triage.needs_ocr:
                    page_tables = self.table_engine.extract_from_pdf(path, p_num)

                # If no vector tables found, fallback to coordinate alignment clustering
                if not page_tables:
                    page_tables = self.table_engine.extract_from_ocr_lines(p_lines, p_num)

                all_tables.extend(page_tables)
            pipeline_steps.append(f"table_extract:{len(all_tables)}_tables")

        # -------------------------------------------------------------
        # 7. Advanced NLP & 2D Key-Value Raycasting
        # -------------------------------------------------------------
        all_flattened_lines = [l for page in ordered_pages_lines for l in page]
        all_entities = self.nlp_engine.extract_entities(all_flattened_lines)
        all_key_values = self.nlp_engine.extract_spatial_key_values(all_flattened_lines)
        pipeline_steps.append(f"nlp_die:{len(all_entities)}_entities")

        # Sequence gap verification
        gap_records = self.healer_engine.detect_sequence_drops(all_flattened_lines)
        all_healing_records.extend(gap_records)
        for g in gap_records:
            warnings.append(f"Sequence gap detected: {g.details}")

        # -------------------------------------------------------------
        # 8. Assemble Page Results & Quality Scoring
        # -------------------------------------------------------------
        pages_result: List[PageResult] = []
        all_confidences: List[float] = []

        for p_idx, p_lines in enumerate(ordered_pages_lines):
            p_num = p_idx + 1
            w, h = page_dimensions[p_idx]
            confs = [l.confidence for l in p_lines]
            all_confidences.extend(confs)
            avg_p_conf = float(np.mean(confs)) if confs else 1.0
            full_txt = "\n".join(l.text for l in p_lines)
            reading_flow_txt = "\n\n".join(l.text for l in p_lines)

            p_tables = [t for t in all_tables if t.page == p_num]
            p_kvs = [kv for kv in all_key_values if kv.page == p_num]

            pages_result.append(
                PageResult(
                    page_number=p_num,
                    width=w,
                    height=h,
                    lines=p_lines,
                    full_text=full_txt,
                    avg_confidence=round(avg_p_conf, 4),
                    line_count=len(p_lines),
                    tables=p_tables,
                    key_values=p_kvs,
                    reading_order_text=reading_flow_txt
                )
            )

        # Confidence distribution
        conf_dist = {"high": 0, "medium": 0, "low": 0}
        for c in all_confidences:
            if c >= settings.CONFIDENCE_HIGH_THRESHOLD:
                conf_dist["high"] += 1
            elif c >= settings.CONFIDENCE_MED_THRESHOLD:
                conf_dist["medium"] += 1
            else:
                conf_dist["low"] += 1

        overall_quality = float(np.mean(all_confidences)) if all_confidences else 1.0

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        pipeline_steps.append(f"completed_{elapsed_ms}ms")

        # Build intermediate result for exporter
        pipeline_res = PipelineResult(
            filename=filename,
            doc_type=triage.doc_type.value,
            page_count=triage.page_count,
            triage=triage,
            pages=pages_result,
            entities=all_entities,
            tables=all_tables,
            key_values=all_key_values,
            universal_markdown="",
            healing_records=all_healing_records,
            quality_score=round(overall_quality, 4),
            confidence_distribution=conf_dist,
            pipeline_steps=pipeline_steps,
            processing_time_ms=elapsed_ms,
            warnings=warnings
        )

        # -------------------------------------------------------------
        # 9. Generate Universal Markdown (OXR Style)
        # -------------------------------------------------------------
        pipeline_res.universal_markdown = UniversalDocumentExporter.to_markdown(pipeline_res)

        logger.info(f"==> DocuForge Pipeline finished in {elapsed_ms}ms (Quality: {overall_quality:.1%})")
        return pipeline_res

