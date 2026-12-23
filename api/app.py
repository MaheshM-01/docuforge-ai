"""
Universal AI Document Intelligence Platform — Main REST Application
Phase 11 Implementation:
  - Complete REST API endpoints connecting all system phases
  - Document processing, validation evaluation, human review workflow
  - Knowledge graph querying, packet synthesis, and RAG Q&A
  - In-process request dispatching and WSGI compliance
"""

from typing import Dict, Any, Optional, Tuple, Set, Union
from decimal import Decimal
import os
import base64
from pathlib import Path

from api.auth import AuthManager, Role
from api.router import APIRouter
from api.schemas import (
    APIStatus,
    BaseAPIResponse,
    HealthResponse,
    ProcessDocumentRequest,
    ProcessDocumentResponse,
    ValidateDocumentRequest,
    ValidateDocumentResponse,
    ReviewCorrectionRequest,
    ReviewActionResponse,
    GraphQueryRequest,
    GraphPathRequest,
    RAGQueryRequest,
    RAGQueryResponse,
)
from backend.orchestrator import MasterPipelineOrchestrator
from validation.models import ComplianceVerdict
from validation.decision_engine import STANDARD_LEGAL_DISCLAIMER
from workflows.models import ReviewTaskStatus, FieldCorrection, CorrectionAction
from rag.models import AnswerStatus


class DocuForgeAPIApp:
    """
    Main DocuForge AI REST API Application.
    Exposes unified routes across all platform layers.
    """

    def __init__(
        self,
        orchestrator: Optional[MasterPipelineOrchestrator] = None,
        auth_manager: Optional[AuthManager] = None,
        auth_enabled: Optional[bool] = None,
    ):
        self.orchestrator = orchestrator or MasterPipelineOrchestrator()
        self.auth_manager = auth_manager or AuthManager(auth_enabled=auth_enabled)
        self.router = APIRouter(prefix="/api/v1", auth_manager=self.auth_manager)
        self._register_routes()

    def handle_request(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        query_params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Any]:
        """Main entry point to dispatch requests."""
        # Serve UI for root or /ui
        clean_path = path.split("?")[0].rstrip("/")
        if not clean_path:
            clean_path = "/"
        if method.upper() == "GET" and clean_path in ("/", "/ui", "/index.html"):
            ui_html = self._get_ui_html()
            return 200, ui_html

        return self.router.dispatch(
            method=method,
            path=path,
            body=body,
            query_params=query_params,
            headers=headers,
        )

    def _get_ui_html(self) -> str:
        """Loads and returns the single-page application dashboard HTML."""
        html_path = Path(__file__).parent / "static" / "index.html"
        if html_path.exists():
            return html_path.read_text(encoding="utf-8")
        frontend_path = Path(__file__).parent.parent / "frontend" / "index.html"
        if frontend_path.exists():
            return frontend_path.read_text(encoding="utf-8")
        return "<html><body><h1>DocuForge AI</h1><p>UI template not found.</p></body></html>"

    def _register_routes(self) -> None:
        """Configures all REST routes."""

        # -------------------------------------------------------------
        # System Health
        # -------------------------------------------------------------
        @self.router.get("/health")
        def health_check(path_params, body, query_params, headers):
            return 200, {
                "status": "success",
                "message": "DocuForge AI Platform Operational",
                "service_name": "DocuForge AI Platform",
                "version": "1.0.0",
                "subsystems": {
                    "ingestion": "healthy",
                    "preprocessing": "healthy",
                    "ocr": "healthy",
                    "nlp_extraction": "healthy",
                    "knowledge_graph": "healthy",
                    "validation_engine": "healthy",
                    "human_review": "healthy",
                    "rag_qna": "healthy",
                },
            }

        # -------------------------------------------------------------
        # Document & Packet Processing
        # -------------------------------------------------------------
        @self.router.post("/documents/process", roles={Role.ADMIN, Role.REVIEWER})
        def process_document(path_params, body, query_params, headers):
            req = ProcessDocumentRequest(**body)
            result = self.orchestrator.process_document(
                packet_id=req.packet_id,
                document_id=req.document_id,
                document_type=req.document_type,
                fields=req.extracted_fields,
                raw_text=req.raw_text,
                tenant_id=req.tenant_id,
            )
            return 200, {
                "status": "success",
                "message": f"Document {req.document_id} processed",
                "packet_id": result.packet_id,
                "document_id": result.document_id,
                "decision": result.decision.value,
                "entity_count": len(req.extracted_fields),
                "findings_count": len(result.validation_report.findings),
                "review_task_id": result.review_task.task_id if result.review_task else None,
            }

        @self.router.post("/documents/upload", roles={Role.ADMIN, Role.REVIEWER})
        def upload_document(path_params, body, query_params, headers):
            """
            Accepts multipart/form-data upload or JSON payload with file_path/bytes:
              - file: document binary (PDF, PNG, JPG, JPEG, TIFF)
              - packet_id: optional packet ID
              - document_type: optional document class (defaults to invoice)
              - tenant_id: optional tenant identifier
            """
            from api.multipart import extract_boundary, parse_multipart_data

            norm_headers = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
            content_type = norm_headers.get("content-type", "")

            # 1. Parse Multipart Form Data
            if "multipart/form-data" in content_type:
                boundary = extract_boundary(content_type)
                if not boundary:
                    return 400, {
                        "status": "error",
                        "message": "Malformed multipart request: missing boundary in Content-Type",
                        "status_code": 400,
                    }
                if not isinstance(body, (bytes, bytearray)):
                    return 400, {
                        "status": "error",
                        "message": "Multipart upload body must be raw binary bytes",
                        "status_code": 400,
                    }

                # Check 50MB payload limit
                if len(body) > 50 * 1024 * 1024:
                    return 413, {
                        "status": "error",
                        "message": "Payload Too Large: document exceeds maximum 50MB limit",
                        "status_code": 413,
                    }

                form_fields, form_files = parse_multipart_data(body, boundary)
                if "file" not in form_files:
                    return 400, {
                        "status": "error",
                        "message": "Missing required 'file' part in multipart form-data upload",
                        "status_code": 400,
                    }

                filename, file_bytes, part_ct = form_files["file"]
                packet_id = form_fields.get("packet_id") or query_params.get("packet_id")
                doc_type = form_fields.get("document_type") or query_params.get("document_type", "invoice")
                tenant_id = form_fields.get("tenant_id") or query_params.get("tenant_id")

            # 2. JSON or Dict payload
            elif isinstance(body, dict):
                packet_id = body.get("packet_id") or query_params.get("packet_id")
                doc_type = body.get("document_type") or query_params.get("document_type", "invoice")
                tenant_id = body.get("tenant_id") or query_params.get("tenant_id")

                if "file_path" in body:
                    f_path = Path(body["file_path"])
                    if not f_path.exists():
                        return 400, {"status": "error", "message": f"File path not found: {f_path}", "status_code": 400}
                    if f_path.stat().st_size > 50 * 1024 * 1024:
                        return 413, {"status": "error", "message": "File exceeds maximum 50MB limit", "status_code": 413}
                    filename = f_path.name
                    with open(f_path, "rb") as f:
                        file_bytes = f.read()
                elif "file_base64" in body:
                    try:
                        file_bytes = base64.b64decode(body["file_base64"])
                    except Exception as e:
                        return 400, {"status": "error", "message": f"Invalid base64 encoding: {e}", "status_code": 400}
                    filename = body.get("filename", "upload_document.pdf")
                    if len(file_bytes) > 50 * 1024 * 1024:
                        return 413, {"status": "error", "message": "File exceeds maximum 50MB limit", "status_code": 413}
                else:
                    return 400, {"status": "error", "message": "Request must include 'file' (multipart), 'file_path', or 'file_base64'", "status_code": 400}
            else:
                return 400, {"status": "error", "message": "Unsupported Content-Type. Use multipart/form-data or application/json", "status_code": 400}

            # 3. Validate File Extension
            allowed_extensions = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif"}
            ext = os.path.splitext(filename)[1].lower()
            if ext not in allowed_extensions:
                return 400, {
                    "status": "error",
                    "message": f"Unsupported file extension '{ext}'. Allowed: {', '.join(sorted(allowed_extensions))}",
                    "status_code": 400,
                }

            # 4. Execute End-to-End Processing
            try:
                result = self.orchestrator.process_bytes(
                    content=file_bytes,
                    filename=filename,
                    packet_id=packet_id,
                    document_type=doc_type,
                    tenant_id=tenant_id,
                )
                return 200, {
                    "status": "success",
                    "message": f"Document {result.document_id} uploaded and processed",
                    "document_id": result.document_id,
                    "packet_id": result.packet_id,
                    "decision": result.decision.value,
                    "extracted_fields": result.extracted_fields,
                    "raw_text": result.raw_text,
                    "page_count": len(result.preprocessed_pages),
                    "ocr_engine": result.ocr_engine_name,
                    "ocr_status": result.ocr_status,
                    "ocr_latency_ms": result.ocr_latency_ms,
                    "ocr_confidence": result.ocr_mean_confidence,
                    "ocr_device": result.ocr_device,
                    "ocr_execution_provider": result.ocr_execution_provider,
                    "gpu_device_name": result.gpu_device_name,
                    "findings_count": len(result.validation_report.findings) if result.validation_report else 0,
                    "validation_findings": [f.model_dump() for f in result.validation_report.findings] if result.validation_report else [],
                    "review_task_id": result.review_task.task_id if result.review_task else None,
                }
            except Exception as exc:
                logger.error("Document upload pipeline error: %s", exc, exc_info=True)
                return 500, {
                    "status": "error",
                    "message": f"Document processing failed: {str(exc)}",
                    "status_code": 500,
                }

        @self.router.post("/documents/extract")
        def extract_document_universal(path_params, body, query_params, headers):
            """Endpoint alias for /documents/extract dispatching to universal extractor."""
            from extraction.universal_extractor import UniversalDocumentExtractor
            if not hasattr(self, "_universal_extractor"):
                self._universal_extractor = UniversalDocumentExtractor()

            from api.multipart import extract_boundary, parse_multipart_data
            norm_headers = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
            content_type = norm_headers.get("content-type", "")

            if "multipart/form-data" in content_type:
                boundary = extract_boundary(content_type)
                if not boundary:
                    return 400, {"status": "error", "message": "Missing boundary in Content-Type", "status_code": 400}
                form_fields, form_files = parse_multipart_data(body, boundary)
                if "file" not in form_files:
                    return 400, {"status": "error", "message": "Missing required 'file' part", "status_code": 400}
                filename, file_bytes, _ = form_files["file"]
            elif isinstance(body, dict):
                if "file_path" in body:
                    f_path = Path(body["file_path"])
                    if not f_path.exists():
                        return 400, {"status": "error", "message": f"File path not found: {f_path}", "status_code": 400}
                    filename = f_path.name
                    with open(f_path, "rb") as f:
                        file_bytes = f.read()
                elif "file_base64" in body:
                    filename = body.get("filename", "upload_document.pdf")
                    file_bytes = base64.b64decode(body["file_base64"])
                else:
                    return 400, {"status": "error", "message": "Request must include 'file', 'file_path', or 'file_base64'", "status_code": 400}
            else:
                return 400, {"status": "error", "message": "Invalid request payload", "status_code": 400}

            res = self._universal_extractor.process(file_bytes=file_bytes, filename=filename)
            return 200, res

        @self.router.get("/documents/{document_id}", roles={Role.ADMIN, Role.REVIEWER, Role.VIEWER})
        def get_document_details(path_params, body, query_params, headers):
            doc_id = path_params["document_id"]
            if hasattr(self.orchestrator, "document_results") and doc_id in self.orchestrator.document_results:
                res = self.orchestrator.document_results[doc_id]
                return 200, {
                    "status": "success",
                    "document_id": doc_id,
                    "packet_id": res.packet_id,
                    "decision": res.decision.value if hasattr(res.decision, "value") else str(res.decision),
                    "extracted_fields": res.extracted_fields,
                    "raw_text": res.raw_text,
                    "page_count": len(res.preprocessed_pages),
                    "ocr_engine": res.ocr_engine_name,
                    "ocr_status": res.ocr_status,
                    "ocr_latency_ms": res.ocr_latency_ms,
                    "ocr_confidence": res.ocr_mean_confidence,
                    "ocr_device": getattr(res, "ocr_device", "cpu"),
                    "ocr_execution_provider": getattr(res, "ocr_execution_provider", "CPUExecutionProvider"),
                    "gpu_device_name": getattr(res, "gpu_device_name", None),
                    "findings_count": len(res.validation_report.findings) if res.validation_report else 0,
                    "validation_findings": [f.model_dump() for f in res.validation_report.findings] if res.validation_report else [],
                    "review_task_id": res.review_task.task_id if res.review_task else None,
                }
            elif doc_id in self.orchestrator.document_fields:
                fields = self.orchestrator.document_fields[doc_id]
                return 200, {
                    "status": "success",
                    "document_id": doc_id,
                    "extracted_fields": fields,
                }
            return 404, {
                "status": "error",
                "message": f"Document {doc_id} not found",
                "status_code": 404,
            }

        # -------------------------------------------------------------
        # Validation & Compliance Engine
        # -------------------------------------------------------------
        @self.router.post("/validation/evaluate", roles={Role.ADMIN, Role.REVIEWER, Role.VIEWER})
        def evaluate_validation(path_params, body, query_params, headers):
            req = ValidateDocumentRequest(**body)
            val_report = self.orchestrator.validation_service.validate_document(
                document_id=req.document_id,
                document_class=req.document_type,
                extracted_fields=req.fields,
                packet_id=req.packet_id,
                tenant_id=req.tenant_id,
            )

            severity_counts = {}
            for f in val_report.findings:
                severity_counts[f.severity.value] = severity_counts.get(f.severity.value, 0) + 1

            return 200, {
                "status": "success",
                "document_id": req.document_id,
                "decision": val_report.verdict.value,
                "finding_counts": severity_counts,
                "findings": [f.model_dump() for f in val_report.findings],
                "statutory_disclaimer": STANDARD_LEGAL_DISCLAIMER,
            }

        # -------------------------------------------------------------
        # Human Review & Correction Workflow
        # -------------------------------------------------------------
        @self.router.get("/review/queue", roles={Role.ADMIN, Role.REVIEWER})
        def get_review_queue(path_params, body, query_params, headers):
            status_param = query_params.get("status")
            status_filter = ReviewTaskStatus(status_param) if status_param else None
            tasks = self.orchestrator.review_manager.get_queue(status=status_filter)
            return 200, {
                "status": "success",
                "count": len(tasks),
                "tasks": [t.model_dump() for t in tasks],
            }

        @self.router.post("/review/{task_id}/correct", roles={Role.ADMIN, Role.REVIEWER})
        def submit_field_correction(path_params, body, query_params, headers):
            task_id = path_params["task_id"]
            req = ReviewCorrectionRequest(**body)
            corr = FieldCorrection(
                correction_id=f"corr_{task_id}_{req.field_name}",
                field_name=req.field_name,
                original_value=None,
                corrected_value=str(req.new_value) if req.new_value is not None else None,
                action=CorrectionAction.OVERRIDE_VALUE,
                reviewer_id=req.reviewer_id,
                reason=req.correction_reason,
            )
            task = self.orchestrator.review_manager.apply_field_correction(
                task_id=task_id,
                correction=corr,
            )
            base_fields = self.orchestrator.document_fields.get(task.document_id, {})
            # Revalidate task to update decision
            new_report = self.orchestrator.review_manager.revalidate_task(
                task_id=task_id,
                base_extracted_fields=base_fields,
                reviewer_id=req.reviewer_id,
            )
            return 200, {
                "status": "success",
                "message": f"Correction applied to field '{req.field_name}'",
                "task_id": task_id,
                "review_status": task.status.value,
                "updated_decision": new_report.verdict.value,
            }

        @self.router.post("/review/{task_id}/approve", roles={Role.ADMIN, Role.REVIEWER})
        def approve_review_task(path_params, body, query_params, headers):
            task_id = path_params["task_id"]
            reviewer_id = body.get("reviewer_id", "admin_reviewer")
            notes = body.get("notes", "Approved by human reviewer")
            task = self.orchestrator.review_manager.approve_task(
                task_id=task_id,
                reviewer_id=reviewer_id,
                notes=notes,
            )
            return 200, {
                "status": "success",
                "message": f"Task {task_id} approved",
                "task_id": task_id,
                "review_status": task.status.value,
            }

        @self.router.post("/review/{task_id}/reject", roles={Role.ADMIN, Role.REVIEWER})
        def reject_review_task(path_params, body, query_params, headers):
            task_id = path_params["task_id"]
            reviewer_id = body.get("reviewer_id", "admin_reviewer")
            reason = body.get("reason", "Rejected due to critical compliance failure")
            task = self.orchestrator.review_manager.reject_task(
                task_id=task_id,
                reviewer_id=reviewer_id,
                reason=reason,
            )
            return 200, {
                "status": "success",
                "message": f"Task {task_id} rejected",
                "task_id": task_id,
                "review_status": task.status.value,
            }

        # -------------------------------------------------------------
        # Knowledge Graph & Packet Intelligence
        # -------------------------------------------------------------
        @self.router.post("/graph/query", roles={Role.ADMIN, Role.REVIEWER, Role.VIEWER})
        def query_knowledge_graph(path_params, body, query_params, headers):
            req = GraphQueryRequest(**body)
            graph = self.orchestrator.get_or_create_graph(req.packet_id)
            nodes = self.orchestrator.intelligence_engine.query_entities(
                graph,
                entity_type=req.entity_type,
                search_value=req.search_value,
                document_id=req.document_id,
            )
            return 200, {
                "status": "success",
                "packet_id": req.packet_id,
                "count": len(nodes),
                "nodes": [n.model_dump() for n in nodes],
            }

        @self.router.get("/graph/{packet_id}/synthesis", roles={Role.ADMIN, Role.REVIEWER, Role.VIEWER})
        def get_packet_synthesis(path_params, body, query_params, headers):
            packet_id = path_params["packet_id"]
            graph = self.orchestrator.get_or_create_graph(packet_id)
            report = self.orchestrator.intelligence_engine.synthesize_packet(graph)
            return 200, {
                "status": "success",
                "report": report.model_dump(),
            }

        @self.router.get("/graph/{packet_id}/details", roles={Role.ADMIN, Role.REVIEWER, Role.VIEWER})
        def get_graph_details(path_params, body, query_params, headers):
            packet_id = path_params["packet_id"]
            graph = self.orchestrator.get_or_create_graph(packet_id)
            nodes = [n.model_dump() for n in graph.nodes_dict.values()]
            edges = [e.model_dump() for e in graph.edges_list]
            return 200, {
                "status": "success",
                "packet_id": packet_id,
                "node_count": len(nodes),
                "edge_count": len(edges),
                "nodes": nodes,
                "edges": edges,
            }

        # -------------------------------------------------------------
        # Document Q&A / RAG Engine
        # -------------------------------------------------------------
        @self.router.post("/rag/query", roles={Role.ADMIN, Role.REVIEWER, Role.VIEWER})
        def answer_document_question(path_params, body, query_params, headers):
            req = RAGQueryRequest(**body)
            pid = req.packet_id or "packet_default"
            rag = self.orchestrator.get_or_create_rag(pid)
            resp = rag.answer_query(
                query=req.query,
                document_id=req.document_id,
                packet_id=req.packet_id,
                top_k=req.top_k,
            )
            return 200, {
                "status": "success",
                "query": resp.query,
                "answer": resp.answer,
                "masked_answer": resp.masked_answer,
                "grounding_status": resp.status.value,
                "confidence": resp.grounding_confidence,
                "citations": [c.model_dump() for c in resp.citations],
                "is_hallucination_prevented": resp.is_hallucination_prevented,
            }
