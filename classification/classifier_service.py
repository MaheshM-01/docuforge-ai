"""
Universal AI Document Intelligence Platform — Master Document & Page Classification Service
Coordinates Tier 1 (Rules/Regex), Tier 2 (ML TF-IDF), and Tier 3 (Layout Heuristics/Vision Hook)
with intelligent routing, confidence gating, multi-document packet separation, and manual review escalation.
"""

import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import pymupdf as fitz

from configs.logging_config import logger
from configs.settings import settings
from document_ingestion.models import IngestionResult, IngestedPage
from classification.models import (
    DocumentClass,
    PageClass,
    ClassifierTier,
    ClassCandidate,
    PageClassificationResult,
    DocumentGroup,
    PacketSeparationResult,
    ClassificationResult,
)
from classification.rule_classifier import RuleBasedClassifier
from classification.ml_classifier import MachineLearningClassifier
from classification.packet_splitter import PacketSplitter


CONFIDENCE_REVIEW_THRESHOLD = 0.70
RULE_FAST_PATH_THRESHOLD = 0.75


class ClassificationService:
    """
    Enterprise-grade Hybrid Classification Service.
    Coordinates multi-tier classification, intelligent routing, multi-packet boundary splitting,
    and confidence-gated human review triage.
    """

    def __init__(self, models_dir: Optional[Path] = None):
        logger.info("Initializing ClassificationService with Tier 1 (Rules), Tier 2 (ML), and PacketSplitter.")
        self.rule_classifier = RuleBasedClassifier()
        self.ml_classifier = MachineLearningClassifier(models_dir=models_dir)
        self.packet_splitter = PacketSplitter()

    def classify_page_text(
        self,
        text: str,
        page_number: int = 1,
        image_path: Optional[Path] = None
    ) -> PageClassificationResult:
        """
        Classify a single page using intelligent multi-tier routing.
        """
        if not text or not text.strip():
            logger.debug("Page %d has empty or unreadable text.", page_number)
            return PageClassificationResult(
                page_number=page_number,
                predicted_page_class=PageClass.UNKNOWN_PAGE,
                predicted_document_class=DocumentClass.UNKNOWN_UNSUPPORTED,
                confidence=0.0,
                tier_used=ClassifierTier.FALLBACK,
                top_candidates=[
                    ClassCandidate(candidate_class=DocumentClass.UNKNOWN_UNSUPPORTED.value, confidence=0.0)
                ],
                reason="No extractable text found on page",
            )

        # -------------------------------------------------------------
        # Step 1: Run Tier 1 Rule-Based & Regex Classifier
        # -------------------------------------------------------------
        rule_result = self.rule_classifier.classify(text, page_number=page_number)

        # Fast-Path: Strong regex or multiple matching keywords (>= 0.75 confidence)
        if rule_result.confidence >= RULE_FAST_PATH_THRESHOLD:
            # Stricter Fast-Path guard for Passport: require contextual MRZ or at least 2 corroborating indicators
            if rule_result.predicted_document_class == DocumentClass.PASSPORT:
                passport_indicators = [
                    kw for kw in rule_result.matched_keywords if kw != "passport"
                ]
                has_mrz = "passport_mrz" in rule_result.extracted_patterns
                if not (has_mrz or len(passport_indicators) >= 2):
                    logger.debug(
                        "Page %d Passport classification withheld from Fast-Path: insufficient corroboration (%d non-passport indicators).",
                        page_number, len(passport_indicators)
                    )
                else:
                    logger.debug(
                        "Page %d resolved via Tier 1 Fast-Path: doc=%s, page=%s (conf=%.2f)",
                        page_number,
                        rule_result.predicted_document_class.value,
                        rule_result.predicted_page_class.value,
                        rule_result.confidence,
                    )
                    return rule_result
            else:
                logger.debug(
                    "Page %d resolved via Tier 1 Fast-Path: doc=%s, page=%s (conf=%.2f)",
                    page_number,
                    rule_result.predicted_document_class.value,
                    rule_result.predicted_page_class.value,
                    rule_result.confidence,
                )
                return rule_result

        # -------------------------------------------------------------
        # Step 2: Run Tier 2 ML Classifier for Ambiguous or Weak Signals
        # -------------------------------------------------------------
        ml_result = self.ml_classifier.classify_text(text, page_number=page_number)

        # -------------------------------------------------------------
        # Step 3: Intelligent Blending & Tier Selection
        # -------------------------------------------------------------
        if rule_result.confidence > 0.0 and ml_result.confidence > 0.0:
            if rule_result.predicted_document_class == ml_result.predicted_document_class:
                # Corroborating evidence: Boost confidence
                boosted_conf = min(0.98, max(rule_result.confidence, ml_result.confidence) + 0.15)
                logger.debug(
                    "Page %d Tier 1 & Tier 2 corroborated on %s (boosted conf: %.2f)",
                    page_number,
                    rule_result.predicted_document_class.value,
                    boosted_conf,
                )
                return PageClassificationResult(
                    page_number=page_number,
                    predicted_page_class=rule_result.predicted_page_class or ml_result.predicted_page_class,
                    predicted_document_class=rule_result.predicted_document_class,
                    confidence=round(boosted_conf, 3),
                    tier_used=ClassifierTier.TIER_1_RULE,
                    top_candidates=rule_result.top_candidates,
                    reason=f"Corroborated by Rules and ML: {rule_result.reason}",
                    matched_keywords=rule_result.matched_keywords,
                    extracted_patterns=rule_result.extracted_patterns,
                    has_signature_stamp_hint=rule_result.has_signature_stamp_hint,
                )
            else:
                # Conflicting predictions: Choose higher calibrated confidence
                if rule_result.confidence >= ml_result.confidence:
                    selected = rule_result
                else:
                    selected = ml_result

                # Aggregate candidates from both
                combined_candidates = []
                seen_classes = set()
                for c in rule_result.top_candidates + ml_result.top_candidates:
                    if c.candidate_class not in seen_classes:
                        seen_classes.add(c.candidate_class)
                        combined_candidates.append(c)

                return PageClassificationResult(
                    page_number=page_number,
                    predicted_page_class=selected.predicted_page_class,
                    predicted_document_class=selected.predicted_document_class,
                    confidence=selected.confidence,
                    tier_used=selected.tier_used,
                    top_candidates=combined_candidates[:3],
                    reason=f"Resolved conflict: {selected.reason}",
                    matched_keywords=rule_result.matched_keywords,
                    extracted_patterns=rule_result.extracted_patterns,
                    has_signature_stamp_hint=rule_result.has_signature_stamp_hint,
                )

        # If only ML had a prediction
        if ml_result.confidence > 0.30:
            return ml_result

        # If only Rule had a prediction
        if rule_result.confidence > 0.20:
            return rule_result

        # -------------------------------------------------------------
        # Step 4: Unknown / Unsupported Fallback
        # -------------------------------------------------------------
        logger.debug("Page %d classified as UNKNOWN_UNSUPPORTED (insufficient features)", page_number)
        return PageClassificationResult(
            page_number=page_number,
            predicted_page_class=PageClass.UNKNOWN_PAGE,
            predicted_document_class=DocumentClass.UNKNOWN_UNSUPPORTED,
            confidence=0.0,
            tier_used=ClassifierTier.FALLBACK,
            top_candidates=[
                ClassCandidate(candidate_class=DocumentClass.UNKNOWN_UNSUPPORTED.value, confidence=0.0)
            ],
            reason="Unrecognized document structure and content",
        )

    def classify_pdf_file(self, pdf_path: Union[str, Path]) -> ClassificationResult:
        """
        Direct classification of a PDF file by extracting text per page and classifying.
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")

        start_time = time.perf_counter()
        doc = fitz.open(path)
        page_results: List[PageClassificationResult] = []

        try:
            for page_idx in range(len(doc)):
                page_num = page_idx + 1
                page = doc[page_idx]
                text = page.get_text("text")
                res = self.classify_page_text(text, page_number=page_num)
                page_results.append(res)
        finally:
            doc.close()

        return self._consolidate_results(
            document_id=path.stem,
            page_results=page_results,
            start_time=start_time,
        )

    def classify_ingestion_result(
        self,
        ingestion_result: IngestionResult,
        extracted_page_texts: Optional[Dict[int, str]] = None
    ) -> ClassificationResult:
        """
        Classify all pages in an IngestionResult.
        Optionally uses provided extracted texts (from OCR or native PDF streams).
        """
        start_time = time.perf_counter()
        page_results: List[PageClassificationResult] = []

        # If no page texts supplied, attempt reading vector text directly from page image/source
        texts = extracted_page_texts or {}

        for page in ingestion_result.pages:
            text = texts.get(page.page_number, "")
            res = self.classify_page_text(
                text=text,
                page_number=page.page_number,
                image_path=page.image_path,
            )
            page_results.append(res)

        return self._consolidate_results(
            document_id=ingestion_result.document_id,
            page_results=page_results,
            start_time=start_time,
        )

    def _consolidate_results(
        self,
        document_id: str,
        page_results: List[PageClassificationResult],
        start_time: float
    ) -> ClassificationResult:
        """
        Consolidate page results, execute packet boundary splitting,
        determine overall document class, and evaluate review thresholds.
        """
        # Multi-document boundary separation
        packet_sep = self.packet_splitter.separate_packets(
            page_results=page_results,
            base_document_id=document_id,
        )

        # Ingest overall document class
        if not page_results:
            overall_class = DocumentClass.UNKNOWN_UNSUPPORTED
            overall_conf = 0.0
            primary_tier = ClassifierTier.FALLBACK
        elif not packet_sep.is_multi_document and packet_sep.packets:
            # Single document packet
            overall_class = packet_sep.packets[0].document_class
            overall_conf = packet_sep.packets[0].confidence
            primary_tier = page_results[0].tier_used
        else:
            # Multi-document packet: Determine primary anchor document
            # Priority: Application Form > Business Document > Agreement > Invoice > Identity Document
            priority_classes = [
                DocumentClass.APPLICATION_FORM,
                DocumentClass.BUSINESS_DOCUMENT,
                DocumentClass.AGREEMENT_CONTRACT,
                DocumentClass.INVOICE,
                DocumentClass.BANK_STATEMENT,
            ]
            detected_classes = [p.document_class for p in packet_sep.packets]
            overall_class = packet_sep.packets[0].document_class

            for p_cls in priority_classes:
                if p_cls in detected_classes:
                    overall_class = p_cls
                    break

            # Calculate weighted average confidence across pages
            overall_conf = round(
                sum(p.confidence for p in page_results) / len(page_results), 3
            ) if page_results else 0.0
            primary_tier = page_results[0].tier_used

        # Check manual review criteria
        requires_review = False
        review_reasons: List[str] = []

        if overall_conf < CONFIDENCE_REVIEW_THRESHOLD:
            requires_review = True
            review_reasons.append(
                f"Overall classification confidence ({overall_conf:.2f}) is below threshold ({CONFIDENCE_REVIEW_THRESHOLD:.2f})"
            )

        if overall_class == DocumentClass.UNKNOWN_UNSUPPORTED:
            requires_review = True
            review_reasons.append("Document could not be identified by any classification tier")

        for p_res in page_results:
            if p_res.confidence < 0.50 and p_res.predicted_document_class != DocumentClass.UNKNOWN_UNSUPPORTED:
                requires_review = True
                review_reasons.append(
                    f"Page {p_res.page_number} has low confidence ({p_res.confidence:.2f})"
                )
                break

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        logger.info(
            "Classification completed for %s: class=%s (conf=%.2f), packets=%d, review=%s in %.2f ms",
            document_id,
            overall_class.value,
            overall_conf,
            len(packet_sep.packets),
            requires_review,
            elapsed_ms,
        )

        return ClassificationResult(
            document_id=document_id,
            overall_document_class=overall_class,
            overall_confidence=overall_conf,
            primary_tier=primary_tier,
            page_classifications=page_results,
            packet_separation=packet_sep,
            requires_manual_review=requires_review,
            review_reasons=review_reasons,
            processing_latency_ms=round(elapsed_ms, 2),
        )
