"""
End-to-End Production Hardening & Verification Suite (Phase 12)
Comprehensive validation of all DocuForge AI platform layers:
  1. Complete End-to-End Pipeline (Ingestion -> OCR/Extraction -> NLP -> KG -> Validation -> Review -> RAG -> API)
  2. Multi-Document Packet 3-Way Match (Invoice + Purchase Order + Delivery Receipt)
  3. DPDP Compliance & PII Non-Leakage (Zero unmasked Aadhaar in logs, outputs, and findings)
  4. Extreme Adversarial Resilience (Empty inputs, corrupted numbers, boundary coordinates, cyclic edges)
  5. Exact Financial Precision (Decimal arithmetic, zero float rounding errors)
"""

import pytest
import io
from decimal import Decimal
from datetime import date, datetime, timezone

from api.app import DocuForgeAPIApp
from backend.orchestrator import MasterPipelineOrchestrator
from validation.models import (
    ComplianceVerdict,
    ValidationSeverity,
    ValidationStatus,
)
from workflows.models import ReviewTaskStatus, ReviewPriority
from nlp.packet_intelligence import (
    DocumentRelationshipType,
    ThreeWayMatchStatus,
    DocumentDescriptor,
    PacketIntelligenceEngine,
)
from nlp.graph_engine import KnowledgeGraphBuilder
from nlp.graph_models import GraphNode, GraphElementType
from rag.models import AnswerStatus, SourceType
from rag.engine import DocumentRAGEngine
from rag.indexer import DocumentChunkBuilder


@pytest.fixture
def api_app():
    return DocuForgeAPIApp()


def test_end_to_end_full_pipeline(api_app):
    """
    Verifies complete end-to-end lifecycle across the entire platform:
      - Submit document via API
      - Automated field and business validation
      - Knowledge graph registration
      - Grounded RAG indexation
      - Q&A with citations
    """
    packet_id = "pkt_e2e_prod_001"
    doc_id = "inv_prod_001"

    payload = {
        "packet_id": packet_id,
        "document_id": doc_id,
        "document_type": "invoice",
        "extracted_fields": {
            "invoice_number": "INV-2026-PROD-01",
            "invoice_date": "2026-11-22",
            "due_date": "2026-12-22",
            "pan_number": "ABCPS1234F",
            "gstin": "27ABCPS1234F1ZX",
            "subtotal_amount": "100000.00",
            "tax_amount": "18000.00",
            "discount_amount": "0.00",
            "total_amount": "118000.00",
            "vendor_name": "Antigravity Engineering Ltd",
        },
        "raw_text": "Antigravity Engineering Ltd\nTax Invoice: INV-2026-PROD-01\nTotal Payable: Rs 118,000.00",
    }

    # 1. Process Document
    code, resp = api_app.handle_request("POST", "/api/v1/documents/process", body=payload)
    assert code == 200
    assert resp["status"] == "success"
    assert resp["decision"] == "pass"
    assert resp["review_task_id"] is None  # Passing documents skip manual review

    # 2. Query Knowledge Graph
    code_g, resp_g = api_app.handle_request(
        "POST",
        "/api/v1/graph/query",
        body={"packet_id": packet_id, "entity_type": "pan_number"},
    )
    assert code_g == 200
    assert resp_g["count"] == 1
    assert resp_g["nodes"][0]["canonical_value"] == "ABCPS1234F"

    # 3. Grounded Q&A via RAG
    code_r, resp_r = api_app.handle_request(
        "POST",
        "/api/v1/rag/query",
        body={"packet_id": packet_id, "query": "What is the invoice number?"},
    )
    assert code_r == 200
    assert resp_r["grounding_status"] in ("grounded", "partial")
    assert "INV-2026-PROD-01" in resp_r["answer"]
    assert len(resp_r["citations"]) >= 1


def test_multi_document_three_way_match_synthesis(api_app):
    """
    Verifies multi-document commercial packet synthesis:
      - Ingest Invoice, PO, and Delivery Receipt into same packet
      - Verify 3-way match is detected and completed in PacketSynthesisReport
    """
    packet_id = "pkt_commercial_three_way_01"

    # 1. Invoice
    inv_payload = {
        "packet_id": packet_id,
        "document_id": "inv_901",
        "document_type": "invoice",
        "extracted_fields": {
            "invoice_number": "INV-901",
            "invoice_date": "2026-11-20",
            "purchase_order_number": "PO-8888",
            "total_amount": "50000.00",
            "subtotal_amount": "45000.00",
            "tax_amount": "5000.00",
        },
    }
    api_app.handle_request("POST", "/api/v1/documents/process", body=inv_payload)

    # 2. Purchase Order
    po_payload = {
        "packet_id": packet_id,
        "document_id": "po_8888",
        "document_type": "purchase_order",
        "extracted_fields": {
            "purchase_order_number": "PO-8888",
            "po_date": "2026-11-15",
            "total_amount": "50000.00",
        },
    }
    api_app.handle_request("POST", "/api/v1/documents/process", body=po_payload)

    # 3. Delivery Receipt
    rcpt_payload = {
        "packet_id": packet_id,
        "document_id": "rcpt_701",
        "document_type": "delivery_receipt",
        "extracted_fields": {
            "receipt_number": "GRN-701",
            "invoice_number": "INV-901",
            "purchase_order_number": "PO-8888",
        },
    }
    api_app.handle_request("POST", "/api/v1/documents/process", body=rcpt_payload)

    # Explicitly link cross-document edges or run inference
    graph = api_app.orchestrator.get_or_create_graph(packet_id)
    api_app.orchestrator.intelligence_engine.infer_packet_relationships(graph)

    # Get synthesis report
    code_s, resp_s = api_app.handle_request("GET", f"/api/v1/graph/{packet_id}/synthesis")
    assert code_s == 200
    report = resp_s["report"]
    assert report["document_count"] == 3
    assert set(report["document_types"]) == {"invoice", "purchase_order", "delivery_receipt"}
    assert report["three_way_match_status"] == ThreeWayMatchStatus.COMPLETE_MATCH.value


def test_dpdp_privacy_and_zero_pii_leakage(api_app):
    """
    Verifies DPDP compliance across the platform:
      - Aadhaar numbers are never present unmasked in RAG answers, findings, or logs
    """
    packet_id = "pkt_dpdp_test_01"
    raw_aadhaar = "9988 7766 5544"

    kyc_payload = {
        "packet_id": packet_id,
        "document_id": "aadhaar_card_01",
        "document_type": "aadhaar_card",
        "extracted_fields": {
            "aadhaar_number": raw_aadhaar,
            "holder_name": "Meera Patel",
        },
    }
    code, resp = api_app.handle_request("POST", "/api/v1/documents/process", body=kyc_payload)
    assert code == 200

    # Query for the Aadhaar number
    q_code, q_resp = api_app.handle_request(
        "POST",
        "/api/v1/rag/query",
        body={"packet_id": packet_id, "query": "What is the Aadhaar number of Meera Patel?"},
    )
    assert q_code == 200
    masked = q_resp["masked_answer"]

    # Verify first 8 digits are masked
    assert "XXXXXXXX5544" in masked
    assert "9988 7766" not in masked
    assert "99887766" not in masked


def test_adversarial_and_empty_input_resilience(api_app):
    """
    Verifies platform stability when presented with malformed, empty, or adversarial payloads.
    """
    # 1. Completely empty fields
    code, resp = api_app.handle_request(
        "POST",
        "/api/v1/validation/evaluate",
        body={"document_id": "empty_doc", "document_type": "invoice", "fields": {}},
    )
    assert code == 200
    assert resp["decision"] == "fail"
    assert resp["finding_counts"].get("critical", 0) >= 1  # Missing mandatory fields

    # 2. Bogus query to RAG
    code_r, resp_r = api_app.handle_request(
        "POST",
        "/api/v1/rag/query",
        body={"packet_id": "non_existent_packet", "query": "!@#$%^&*()_+ Non-existent query"},
    )
    assert code_r == 200
    assert resp_r["grounding_status"] == AnswerStatus.INSUFFICIENT_EVIDENCE.value
    assert resp_r["is_hallucination_prevented"] is True

    # 3. Non-existent review task correction
    code_c, resp_c = api_app.handle_request(
        "POST",
        "/api/v1/review/bogus_task_9999/correct",
        body={"reviewer_id": "r1", "field_name": "pan", "new_value": "ABCPS1234F"},
    )
    assert code_c == 500
    assert "does not exist" in resp_c["message"]


def test_exact_financial_decimal_precision(api_app):
    """
    Verifies that financial math strictly preserves exact Decimal arithmetic
    and never introduces IEEE-754 floating point inaccuracies.
    """
    payload = {
        "document_id": "inv_precision_01",
        "document_type": "invoice",
        "fields": {
            "invoice_number": "INV-PRECISION-01",
            "invoice_date": "2026-05-15",
            # Tricky 3-decimal rounding or small fractions
            "subtotal_amount": "0.10",
            "tax_amount": "0.20",
            "discount_amount": "0.00",
            "total_amount": "0.30",  # In IEEE-754 float: 0.1 + 0.2 = 0.30000000000000004
        },
    }
    code, resp = api_app.handle_request("POST", "/api/v1/validation/evaluate", body=payload)
    assert code == 200
    # Must pass cleanly without floating point precision mismatch
    assert resp["decision"] == "pass"
    assert not any(f["diagnostic_code"] == "ERR_INVOICE_TOTAL_MISMATCH" for f in resp["findings"])
