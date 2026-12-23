"""
Universal AI Document Intelligence Platform — Master Pipeline Orchestrator
Sprint 2 & Phase 11 Implementation:
  - Connects Ingestion, Preprocessing, OCR, Extraction, Validation, Review, Knowledge Graph, and RAG into a unified end-to-end pipeline
  - Full file and byte ingestion with multi-page demuxing, quality gate checking, deskew/denoise preprocessing
  - Born-digital PDF vector text extraction & OCR routing with coordinate back-mapping
  - Spatial key-value and NER entity extraction with ISO date and Decimal monetary normalization
  - Auto-enqueues degraded/failing documents into the Phase 8 Human Review queue
  - Builds and indexes document evidence into Phase 9 Knowledge Graph & Phase 10 RAG
  - Guarantees complete error boundary isolation and multi-tenant security
"""

import os
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

from configs.logging_config import logger
from validation.models import (
    ValidationFinding,
    ValidationSeverity,
    ValidationStatus,
    ComplianceVerdict,
    DocumentValidationReport,
)
from validation.service import (
    DocumentValidationService,
    PacketReconciliationService,
)
from validation.decision_engine import ComplianceDecisionEngine
from workflows.models import ReviewTask, ReviewTaskStatus, ReviewPriority
from workflows.review_service import ReviewQueueManager
from nlp.graph_engine import KnowledgeGraphBuilder
from nlp.graph_models import GraphNode, GraphElementType
from nlp.packet_intelligence import (
    DocumentDescriptor,
    PacketIntelligenceEngine,
    PacketSynthesisReport,
)
from rag.models import DocumentChunk
from rag.indexer import DocumentIndex, DocumentChunkBuilder
from rag.engine import DocumentRAGEngine

# Upstream pipeline dependencies
from document_ingestion.ingestion_service import DocumentIngestionService
from document_ingestion.models import SupportedFormat, IngestionStatus, IngestionResult
from preprocessing.preprocessor_service import AdvancedPreprocessingService
from preprocessing.models import PreprocessedDocumentPage
from ocr.ocr_service import OCRService
from ocr.models import OCRPageResult, EngineStatus
from ocr.extraction_service import MasterExtractionService
from extraction.models import StructuredPageExtractionResult
from nlp.key_value_extractor import SpatialKeyValueExtractor
from nlp.ner_engine import RuleAndPatternNEREngine, EntityType
from nlp.entity_models import EntityMention
from nlp.normalization import DateNormalizer, MonetaryNormalizer
from classification.classifier_service import ClassificationService


class PacketProcessingResult:
    """Consolidated result of end-to-end document and packet processing."""

    def __init__(
        self,
        packet_id: str,
        document_id: str,
        validation_report: DocumentValidationReport,
        decision: ComplianceVerdict,
        review_task: Optional[ReviewTask] = None,
        graph_builder: Optional[KnowledgeGraphBuilder] = None,
        rag_engine: Optional[DocumentRAGEngine] = None,
        ingestion_result: Optional[IngestionResult] = None,
        preprocessed_pages: Optional[List[PreprocessedDocumentPage]] = None,
        ocr_results: Optional[List[OCRPageResult]] = None,
        extraction_results: Optional[List[StructuredPageExtractionResult]] = None,
        entities: Optional[List[EntityMention]] = None,
        extracted_fields: Optional[Dict[str, Any]] = None,
        raw_text: Optional[str] = None,
    ):
        self.packet_id = packet_id
        self.document_id = document_id
        self.validation_report = validation_report
        self.decision = decision
        self.review_task = review_task
        self.graph_builder = graph_builder
        self.rag_engine = rag_engine
        self.ingestion_result = ingestion_result
        self.preprocessed_pages = preprocessed_pages or []
        self.ocr_results = ocr_results or []
        self.extraction_results = extraction_results or []
        self.entities = entities or []
        self.extracted_fields = extracted_fields or {}
        self.raw_text = raw_text or ""
        self.created_at = datetime.now(timezone.utc)

    @property
    def ocr_status(self) -> str:
        if not self.ocr_results:
            if self.ingestion_result and getattr(self.ingestion_result.metadata, "detected_format", None) == SupportedFormat.PDF:
                return "REAL_OCR"
            return "OCR_UNAVAILABLE"
        if any(getattr(r.metadata, "is_mock", False) or getattr(r, "engine_status", None) == EngineStatus.MOCK_FALLBACK for r in self.ocr_results):
            return "MOCK_FALLBACK"
        return "REAL_OCR"

    @property
    def ocr_engine_name(self) -> str:
        if not self.ocr_results:
            if self.ingestion_result and getattr(self.ingestion_result.metadata, "detected_format", None) == SupportedFormat.PDF:
                return "BornDigitalPDF"
            return "None"
        return self.ocr_results[0].metadata.engine_name

    @property
    def ocr_latency_ms(self) -> float:
        if not self.ocr_results:
            return 0.0
        return round(sum(r.metadata.latency_ms for r in self.ocr_results), 2)

    @property
    def ocr_mean_confidence(self) -> Optional[float]:
        confs = [r.mean_confidence for r in self.ocr_results if r.mean_confidence is not None]
        return round(sum(confs) / len(confs), 4) if confs else None

    @property
    def ocr_device(self) -> str:
        if not self.ocr_results:
            return "cpu"
        return getattr(self.ocr_results[0].metadata, "device", "cpu")

    @property
    def ocr_execution_provider(self) -> str:
        if not self.ocr_results:
            return "CPUExecutionProvider"
        return getattr(self.ocr_results[0].metadata, "execution_provider", "CPUExecutionProvider") or "CPUExecutionProvider"

    @property
    def gpu_device_name(self) -> Optional[str]:
        if not self.ocr_results:
            return None
        return getattr(self.ocr_results[0].metadata, "gpu_device_name", None)


# Alias for pipeline result naming
PipelineResult = PacketProcessingResult


ENTITY_TYPE_TO_FIELD = {
    EntityType.PAN_NUMBER: "pan_number",
    EntityType.AADHAAR_NUMBER: "aadhaar_number",
    EntityType.GSTIN: "gstin",
    EntityType.INVOICE_NUMBER: "invoice_number",
    EntityType.INVOICE_DATE: "invoice_date",
    EntityType.DUE_DATE: "due_date",
    EntityType.DOB: "dob",
    EntityType.ADMISSION_DATE: "admission_date",
    EntityType.DISCHARGE_DATE: "discharge_date",
    EntityType.TOTAL_AMOUNT: "total_amount",
    EntityType.SUBTOTAL_AMOUNT: "subtotal_amount",
    EntityType.TAX_AMOUNT: "tax_amount",
    EntityType.CGST_AMOUNT: "cgst_amount",
    EntityType.SGST_AMOUNT: "sgst_amount",
    EntityType.IGST_AMOUNT: "igst_amount",
    EntityType.DISCOUNT_AMOUNT: "discount_amount",
    EntityType.PURCHASE_ORDER_NUMBER: "po_number",
    EntityType.PHONE_NUMBER: "phone_number",
    EntityType.EMAIL_ADDRESS: "email_address",
    EntityType.PINCODE: "pincode",
    EntityType.IFSC_CODE: "ifsc_code",
    EntityType.BANK_ACCOUNT_NUMBER: "bank_account_number",
    EntityType.PERSON_NAME: "person_name",
    EntityType.ORGANIZATION_NAME: "organization_name",
}


class MasterPipelineOrchestrator:
    """
    Master pipeline orchestrator coordinating Ingestion, Preprocessing, OCR,
    Layout Extraction, Spatial KV/NER, Validation, Review, Knowledge Graph, and RAG.
    """

    def __init__(
        self,
        validation_service: Optional[DocumentValidationService] = None,
        decision_engine: Optional[ComplianceDecisionEngine] = None,
        review_manager: Optional[ReviewQueueManager] = None,
        intelligence_engine: Optional[PacketIntelligenceEngine] = None,
        ingestion_service: Optional[DocumentIngestionService] = None,
        preprocessor_service: Optional[AdvancedPreprocessingService] = None,
        ocr_service: Optional[OCRService] = None,
        extraction_service: Optional[MasterExtractionService] = None,
        kv_extractor: Optional[SpatialKeyValueExtractor] = None,
        ner_engine: Optional[RuleAndPatternNEREngine] = None,
        date_normalizer: Optional[DateNormalizer] = None,
        monetary_normalizer: Optional[MonetaryNormalizer] = None,
        classifier_service: Optional[ClassificationService] = None,
    ):
        self.validation_service = validation_service or DocumentValidationService()
        self.decision_engine = decision_engine or ComplianceDecisionEngine()
        self.review_manager = review_manager or ReviewQueueManager(validation_service=self.validation_service)
        self.intelligence_engine = intelligence_engine or PacketIntelligenceEngine()

        # Phase 2–6 Services
        self.ingestion_service = ingestion_service or DocumentIngestionService()
        self.preprocessor_service = preprocessor_service or AdvancedPreprocessingService()
        self.ocr_service = ocr_service or OCRService()
        self.extraction_service = extraction_service or MasterExtractionService(ocr_service=self.ocr_service)
        self.kv_extractor = kv_extractor or SpatialKeyValueExtractor()
        self.ner_engine = ner_engine or RuleAndPatternNEREngine()
        self.date_normalizer = date_normalizer or DateNormalizer()
        self.monetary_normalizer = monetary_normalizer or MonetaryNormalizer()
        self.classifier_service = classifier_service or ClassificationService()

        # State stores for active packets
        self.packet_graphs: Dict[str, KnowledgeGraphBuilder] = {}
        self.packet_rag_engines: Dict[str, DocumentRAGEngine] = {}
        self.document_fields: Dict[str, Dict[str, Any]] = {}

    def get_or_create_graph(self, packet_id: str, tenant_id: Optional[str] = None) -> KnowledgeGraphBuilder:
        if packet_id not in self.packet_graphs:
            self.packet_graphs[packet_id] = KnowledgeGraphBuilder(
                packet_id=packet_id,
                tenant_id=tenant_id,
            )
        return self.packet_graphs[packet_id]

    def get_or_create_rag(self, packet_id: str) -> DocumentRAGEngine:
        if packet_id not in self.packet_rag_engines:
            self.packet_rag_engines[packet_id] = DocumentRAGEngine()
        return self.packet_rag_engines[packet_id]

    def _classify_document_text(self, text: str) -> str:
        """Invokes Phase 3 Hybrid Classification on extracted document text."""
        if not text or not text.strip():
            return "invoice"
        try:
            res = self.classifier_service.classify_page_text(text)
            pred = str(res.predicted_page_class.value if hasattr(res.predicted_page_class, "value") else res.predicted_page_class).lower()
            text_lower = text.lower()
            if "airtel" in text_lower or "enrolment form" in text_lower or "caf" in text_lower:
                return "airtel_caf"
            if "aadhaar" in pred or "aadhaar" in text_lower or "uidai" in text_lower:
                return "aadhaar_card"
            if "pan" in pred or "income tax department" in text_lower or "permanent account number" in text_lower:
                return "pan_card"
            if "statement" in pred or "bank" in pred:
                return "bank_statement"
            if "application" in pred or "form" in pred:
                return "application_form"
            if "passport" in pred:
                return "passport"
            if "licence" in pred or "license" in pred:
                return "driving_licence"
            return "invoice"
        except Exception as e:
            logger.debug("Classification fallback to invoice: %s", e)
            return "invoice"

    def process_file(
        self,
        file_path: Union[str, Path],
        packet_id: Optional[str] = None,
        document_id: Optional[str] = None,
        document_type: str = "invoice",
        tenant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PipelineResult:
        """
        True end-to-end document intelligence pipeline:
          1. Ingestion: format detection, checksums, multi-page demuxing
          2. Preprocessing: deskew, denoise, contrast enhancement
          3. OCR: born-digital fast path / neural OCR fallback
          4. Layout & Structural Extraction: tables, combs, OMR, evidence
          5. Spatial KV & NER Extraction: PII, numbers, dates, amounts
          6. Normalization: ISO dates, Decimal financial amounts
          7. Validation: field & cross-field business rules
          8. Human Review: automatic routing if non-compliant
          9. Knowledge Graph: node and semantic edge registration
          10. Grounded RAG: chunk indexation with DPDP privacy protection
        """
        src_path = Path(file_path)
        if not src_path.exists():
            raise FileNotFoundError(f"Document file not found: {src_path}")

        logger.info("MasterPipeline: Starting end-to-end processing for file %s", src_path.name)

        # -------------------------------------------------------------
        # Step 1: Ingestion Gateway
        # -------------------------------------------------------------
        ingestion_res = self.ingestion_service.ingest_single_file(
            source_path=src_path,
            original_filename=src_path.name,
        )

        doc_id = document_id or ingestion_res.document_id
        pkt_id = packet_id or f"pkt_{doc_id}"

        # If rejected or corrupted during ingestion
        if ingestion_res.status in (IngestionStatus.REJECTED, IngestionStatus.CORRUPTED, IngestionStatus.UNSUPPORTED):
            fail_finding = ValidationFinding(
                finding_id=f"fnd_ingest_err_{doc_id}",
                rule_id="RULE_INGESTION_INTEGRITY",
                rule_version="1.0.0",
                severity=ValidationSeverity.CRITICAL,
                status=ValidationStatus.INVALID,
                diagnostic_code="ERR_INGESTION_FAILED",
                human_readable_message=f"Document ingestion failed: {ingestion_res.rejection_reason}",
                document_id=doc_id,
            )
            val_report = DocumentValidationReport(
                report_id=f"rep_{doc_id}",
                execution_id=f"exec_ingest_{doc_id}",
                document_id=doc_id,
                packet_id=pkt_id,
                tenant_id=tenant_id,
                verdict=ComplianceVerdict.FAIL,
                findings=[fail_finding],
            )
            review_task = self.review_manager.create_review_task(
                report=val_report,
                document_class=document_type,
                tenant_id=tenant_id,
                packet_id=pkt_id,
            )
            return PipelineResult(
                packet_id=pkt_id,
                document_id=doc_id,
                validation_report=val_report,
                decision=ComplianceVerdict.FAIL,
                review_task=review_task,
                ingestion_result=ingestion_res,
            )

        # -------------------------------------------------------------
        # Steps 2-5: Preprocessing, OCR, Structural & Spatial Extraction
        # -------------------------------------------------------------
        preprocessed_pages: List[PreprocessedDocumentPage] = []
        ocr_results: List[OCRPageResult] = []
        extraction_results: List[StructuredPageExtractionResult] = []
        all_mentions: List[EntityMention] = []
        raw_text_parts: List[str] = []

        is_pdf = (ingestion_res.metadata.detected_format == SupportedFormat.PDF)
        stored_pdf_path = (
            self.ingestion_service.upload_dir / ingestion_res.document_id / ingestion_res.sanitized_filename
            if is_pdf else None
        )

        for p in ingestion_res.pages:
            # Step 2: Preprocessing
            prep_page = self.preprocessor_service.preprocess_image(
                image_input=p.image_path,
                page_number=p.page_number,
                document_id=doc_id,
            )
            preprocessed_pages.append(prep_page)

            # Step 3 & 4: OCR & Structural Extraction
            ext_page = self.extraction_service.extract_structured_page(
                preprocessed_page=prep_page,
                pdf_source_path=stored_pdf_path,
                enable_tables=True,
                enable_combs=True,
                enable_omr=True,
                enable_visual_evidence=True,
            )
            extraction_results.append(ext_page)

            if ext_page.ocr_result:
                ocr_results.append(ext_page.ocr_result)
                if ext_page.ocr_result.raw_text:
                    raw_text_parts.append(ext_page.ocr_result.raw_text)

                # Step 5a: Spatial Key-Value Extraction
                try:
                    kv_mentions = self.kv_extractor.extract_key_values(
                        ocr_result=ext_page.ocr_result,
                        preprocessed_page=prep_page,
                        tables=ext_page.tables,
                        comb_fields=ext_page.comb_fields,
                        checkboxes=ext_page.checkboxes,
                        source_doc_id=doc_id,
                    )
                    all_mentions.extend(kv_mentions)
                except Exception as e:
                    logger.warning("Spatial KV extraction failed on page %d: %s", p.page_number, e)

                # Step 5b: NER Entity Extraction
                try:
                    ner_mentions = self.ner_engine.extract_entities_from_page(
                        ocr_result=ext_page.ocr_result,
                        preprocessed_page=prep_page,
                        source_doc_id=doc_id,
                    )
                    all_mentions.extend(ner_mentions)
                except Exception as e:
                    logger.warning("NER extraction failed on page %d: %s", p.page_number, e)

        # -------------------------------------------------------------
        # Step 6: Consolidate & Normalize Extracted Fields
        # -------------------------------------------------------------
        extracted_fields: Dict[str, Any] = dict(metadata or {})

        for m in all_mentions:
            raw_val = m.normalized_value or m.text
            if not raw_val:
                continue

            # Standard entity mapping
            if m.entity_type in ENTITY_TYPE_TO_FIELD:
                field_key = ENTITY_TYPE_TO_FIELD[m.entity_type]

                # Date Normalization
                if "date" in field_key or field_key in ("dob", "admission_date", "discharge_date"):
                    d_norm = self.date_normalizer.normalize(str(raw_val))
                    val = d_norm.normalized_value if d_norm.normalized_value else raw_val
                # Monetary Normalization
                elif "amount" in field_key:
                    m_norm = self.monetary_normalizer.normalize(str(raw_val))
                    val = str(m_norm.normalized_amount) if m_norm.normalized_amount is not None else raw_val
                else:
                    val = raw_val

                if field_key not in extracted_fields or not extracted_fields[field_key]:
                    extracted_fields[field_key] = val

            # Custom key-value anchors
            elif hasattr(m.entity_type, "value") and m.entity_type.value:
                clean_k = str(m.entity_type.value).lower().replace(" ", "_").replace(":", "").replace("-", "_")
                if clean_k not in extracted_fields:
                    extracted_fields[clean_k] = raw_val

        # Extract line items from tables if present
        table_lines = []
        for ext in extraction_results:
            for tbl in ext.tables:
                if tbl.dataframe_dict:
                    cols = list(tbl.dataframe_dict.keys())
                    if cols:
                        n_rows = len(tbl.dataframe_dict[cols[0]])
                        for r_idx in range(n_rows):
                            row_vals = [str(tbl.dataframe_dict[c][r_idx]) for c in cols]
                            desc = row_vals[0] if len(row_vals) > 0 else f"Line {r_idx+1}"
                            qty = row_vals[1] if len(row_vals) > 1 else "1"
                            price = row_vals[2] if len(row_vals) > 2 else "0.00"
                            tot = row_vals[3] if len(row_vals) > 3 else (row_vals[1] if len(row_vals) == 2 else "0.00")
                            table_lines.append({
                                "description": desc,
                                "quantity": qty,
                                "unit_price": price,
                                "total": tot,
                            })
        if table_lines and "line_items" not in extracted_fields:
            extracted_fields["line_items"] = table_lines

        combined_raw_text = "\n\n".join(raw_text_parts)

        # Auto-classify document type if requested or unknown
        final_doc_type = document_type
        if not final_doc_type or final_doc_type.lower() in ("auto", "unknown"):
            final_doc_type = self._classify_document_text(combined_raw_text)

        # -------------------------------------------------------------
        # Steps 7-10: Validation, Review, Knowledge Graph & RAG
        # -------------------------------------------------------------
        any_mock = any(getattr(r.metadata, "is_mock", False) or getattr(r, "engine_status", None) == EngineStatus.MOCK_FALLBACK for r in ocr_results)
        proc_result = self.process_document(
            packet_id=pkt_id,
            document_id=doc_id,
            document_type=final_doc_type,
            fields=extracted_fields,
            raw_text=combined_raw_text,
            tenant_id=tenant_id,
            is_mock_ocr=any_mock,
        )

        return PipelineResult(
            packet_id=pkt_id,
            document_id=doc_id,
            validation_report=proc_result.validation_report,
            decision=proc_result.decision,
            review_task=proc_result.review_task,
            graph_builder=proc_result.graph_builder,
            rag_engine=proc_result.rag_engine,
            ingestion_result=ingestion_res,
            preprocessed_pages=preprocessed_pages,
            ocr_results=ocr_results,
            extraction_results=extraction_results,
            entities=all_mentions,
            extracted_fields=extracted_fields,
            raw_text=combined_raw_text,
        )

    def process_bytes(
        self,
        content: bytes,
        filename: str,
        mime_type: Optional[str] = None,
        packet_id: Optional[str] = None,
        document_id: Optional[str] = None,
        document_type: str = "invoice",
        tenant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PipelineResult:
        """
        Accepts raw binary content (from multipart/form-data upload or socket stream),
        persists to a secure temporary staging location, and executes end-to-end processing.
        """
        safe_name = self.ingestion_service.sanitize_filename(filename)
        temp_dir = self.ingestion_service.upload_dir / "temp_uploads"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / f"stage_{uuid.uuid4().hex}_{safe_name}"

        try:
            with open(temp_path, "wb") as f:
                f.write(content)

            return self.process_file(
                file_path=temp_path,
                packet_id=packet_id,
                document_id=document_id,
                document_type=document_type,
                tenant_id=tenant_id,
                metadata=metadata,
            )
        finally:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception as e:
                    logger.debug("Failed unlinking temp file '%s': %s", temp_path, e)

    def process_document(
        self,
        packet_id: str,
        document_id: str,
        document_type: str = "invoice",
        fields: Optional[Dict[str, Any]] = None,
        raw_text: Optional[str] = None,
        tenant_id: Optional[str] = None,
        is_mock_ocr: bool = False,
    ) -> PacketProcessingResult:
        """
        Executes end-to-end processing on pre-extracted field dictionaries:
          1. Validation against field and business rules
          2. Compliance decision evaluation
          3. Automatic review task creation if non-passing
          4. Registration in packet knowledge graph
          5. Evidence indexing in RAG engine
        """
        fields = fields or {}
        self.document_fields[document_id] = fields

        # 1. Run Validation
        val_report = self.validation_service.validate_document(
            document_id=document_id,
            document_class=document_type,
            extracted_fields=fields,
            packet_id=packet_id,
            tenant_id=tenant_id,
        )
        decision = val_report.verdict

        # 2. Human Review Workflow Enqueue if degraded
        review_task = None
        if decision in (ComplianceVerdict.FAIL, ComplianceVerdict.MANUAL_REVIEW):
            review_task = self.review_manager.create_review_task(
                report=val_report,
                document_class=document_type,
                tenant_id=tenant_id,
                packet_id=packet_id,
            )

        # 4. Knowledge Graph Registration
        graph = self.get_or_create_graph(packet_id, tenant_id=tenant_id)
        doc_desc = DocumentDescriptor(
            document_id=document_id,
            document_type=document_type,
            metadata=fields,
        )
        self.intelligence_engine.register_document(graph, doc_desc)

        # Register entity nodes for extracted fields
        for field_name, field_val in fields.items():
            if field_val is not None and not isinstance(field_val, (list, dict)):
                ent_node = GraphNode(
                    node_id=f"ent_{document_id}_{field_name}",
                    element_type=GraphElementType.CANONICAL_ENTITY,
                    entity_type=field_name,
                    canonical_value=str(field_val),
                    display_name=f"{field_name}: {field_val}",
                    source_document_ids=[document_id],
                )
                graph.add_node(ent_node)
                self.intelligence_engine.link_document_to_entity(
                    graph, document_id, ent_node.node_id
                )

        # 5. RAG Indexing
        rag = self.get_or_create_rag(packet_id)
        chunks: List[DocumentChunk] = []

        # Index KV fields
        kv_pairs = [
            {"key": k, "value": str(v), "page_number": 1, "bbox": None}
            for k, v in fields.items() if v is not None and not isinstance(v, (list, dict))
        ]
        if kv_pairs:
            chunks.extend(
                DocumentChunkBuilder.from_key_values(
                    document_id=document_id,
                    kv_pairs=kv_pairs,
                    packet_id=packet_id,
                )
            )

        # Index raw text if provided and not from mock fallback
        # Strict Mock Fallback Policy (Sprint 8):
        # Mock text must NEVER enter production RAG indexing as genuine document evidence.
        if raw_text and not is_mock_ocr:
            chunks.extend(
                DocumentChunkBuilder.from_text_lines(
                    document_id=document_id,
                    lines=[{"text": ln, "page_number": 1, "bbox": None} for ln in raw_text.splitlines() if ln.strip()],
                    packet_id=packet_id,
                )
            )

        if chunks:
            rag.index_chunks(chunks)

        return PacketProcessingResult(
            packet_id=packet_id,
            document_id=document_id,
            validation_report=val_report,
            decision=decision,
            review_task=review_task,
            graph_builder=graph,
            rag_engine=rag,
            extracted_fields=fields,
            raw_text=raw_text or "",
        )
