"""
Unit & Integration Tests for Phase 10: AI Question Answering & RAG
Verifies:
  - Document chunk indexing across OCR lines, Key-Values, Entities, and Tables
  - Deterministic BM25 retrieval and relevance scoring
  - Grounded answer formulation with citations (document_id, page_number, bbox, snippet)
  - Anti-hallucination guardrail: Returns INSUFFICIENT_EVIDENCE on ungrounded queries
  - DPDP compliance: Masking sensitive PII (Aadhaar numbers) in synthesized answers
  - Packet-scoped and document-scoped filtering
"""

import pytest
from rag.models import (
    SourceType,
    AnswerStatus,
    Citation,
    DocumentChunk,
    RAGResponse,
)
from rag.indexer import (
    DocumentIndex,
    DocumentChunkBuilder,
)
from rag.engine import (
    DocumentRAGEngine,
    _mask_answer_pii,
)


@pytest.fixture
def rag_engine():
    engine = DocumentRAGEngine()
    
    # 1. OCR text lines
    text_chunks = DocumentChunkBuilder.from_text_lines(
        document_id="inv_001",
        lines=[
            {"text": "Tax Invoice for Commercial Services", "page_number": 1, "bbox": (0.1, 0.2, 0.15, 0.8)},
            {"text": "Subtotal: Rs 45,000.00 and SGST: Rs 4,050.00", "page_number": 1, "bbox": (0.7, 0.5, 0.75, 0.9)},
            {"text": "Terms: Net 30 days payable to HDFC Bank", "page_number": 2, "bbox": (0.8, 0.1, 0.85, 0.5)},
        ],
        packet_id="packet_100",
    )
    
    # 2. Key-Value pairs
    kv_chunks = DocumentChunkBuilder.from_key_values(
        document_id="inv_001",
        kv_pairs=[
            {"key": "Invoice Number", "value": "INV-2026-99", "page_number": 1, "bbox": (0.2, 0.2, 0.25, 0.5)},
            {"key": "Total Amount", "value": "53,100.00", "page_number": 1, "bbox": (0.8, 0.6, 0.85, 0.9)},
            {"key": "Vendor Name", "value": "TechFlow Solutions Pvt Ltd", "page_number": 1, "bbox": (0.15, 0.1, 0.2, 0.5)},
        ],
        packet_id="packet_100",
    )

    # 3. Aadhaar KYC document
    kyc_chunks = DocumentChunkBuilder.from_key_values(
        document_id="kyc_aadhaar_01",
        kv_pairs=[
            {"key": "Aadhaar Number", "value": "9876 5432 1098", "page_number": 1, "bbox": (0.4, 0.3, 0.45, 0.7)},
            {"key": "Holder Name", "value": "Sunil Kumar", "page_number": 1, "bbox": (0.3, 0.3, 0.35, 0.6)},
        ],
        packet_id="packet_100",
    )

    # 4. Table chunk
    table_chunks = DocumentChunkBuilder.from_tables(
        document_id="inv_001",
        tables=[
            {
                "rows": [
                    ["Item", "Quantity", "Rate", "Amount"],
                    ["Cloud Hosting Pro", "1", "45000.00", "45000.00"],
                ],
                "page_number": 1,
                "bbox": (0.4, 0.1, 0.6, 0.9),
            }
        ],
        packet_id="packet_100",
    )

    engine.index_chunks(text_chunks + kv_chunks + kyc_chunks + table_chunks)
    return engine


def test_grounded_answer_invoice_number(rag_engine):
    """Verifies retrieval of exact invoice number with citation and high confidence."""
    response = rag_engine.answer_query("What is the invoice number?")

    assert response.status == AnswerStatus.GROUNDED
    assert response.grounding_confidence >= 0.70
    assert "INV-2026-99" in response.answer
    assert not response.is_hallucination_prevented
    assert len(response.citations) >= 1

    cit = response.citations[0]
    assert cit.document_id == "inv_001"
    assert cit.page_number == 1
    assert cit.bbox == (0.2, 0.2, 0.25, 0.5)
    assert "INV-2026-99" in cit.snippet


def test_grounded_answer_total_amount(rag_engine):
    """Verifies retrieval of total amount from key-value pairs."""
    response = rag_engine.answer_query("What is the total amount?")

    assert response.status == AnswerStatus.GROUNDED
    assert "53,100.00" in response.answer
    assert response.citations[0].bbox == (0.8, 0.6, 0.85, 0.9)


def test_table_row_query(rag_engine):
    """Verifies retrieval of line item data from indexed table rows."""
    response = rag_engine.answer_query("Cloud Hosting Pro")

    assert response.status in (AnswerStatus.GROUNDED, AnswerStatus.PARTIAL)
    assert "Cloud Hosting Pro" in response.answer
    assert any(c.source_type == SourceType.TABLE for c in response.citations)


def test_anti_hallucination_guardrail(rag_engine):
    """
    Verifies that querying for missing/fabricated information returns
    INSUFFICIENT_EVIDENCE and prevents hallucination.
    """
    response = rag_engine.answer_query("What is the flight number and airline gate?")

    assert response.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert response.is_hallucination_prevented is True
    assert response.grounding_confidence == 0.0
    assert len(response.citations) == 0
    assert "does not contain sufficient evidence" in response.answer


def test_dpdp_pii_masking_aadhaar(rag_engine):
    """
    Verifies that answering queries regarding Aadhaar strictly redacts
    the first 8 digits in the masked_answer according to DPDP regulations.
    """
    response = rag_engine.answer_query("What is the Aadhaar number of Sunil Kumar?")

    assert response.status in (AnswerStatus.GROUNDED, AnswerStatus.PARTIAL)
    assert "XXXXXXXX1098" in response.masked_answer
    # Unmasked 12 digits must not be present in masked_answer
    assert "987654321098" not in response.masked_answer
    assert "9876 5432 1098" not in response.masked_answer


def test_document_scoping(rag_engine):
    """Verifies query can be scoped to a specific document ID."""
    # Query for vendor with document scoping to kyc_aadhaar_01 (where it does not exist)
    response = rag_engine.answer_query(
        "Who is the vendor?",
        document_id="kyc_aadhaar_01",
    )
    assert response.status == AnswerStatus.INSUFFICIENT_EVIDENCE

    # Query for vendor scoped to inv_001 (where it exists)
    response_inv = rag_engine.answer_query(
        "Who is the vendor?",
        document_id="inv_001",
    )
    assert response_inv.status in (AnswerStatus.GROUNDED, AnswerStatus.PARTIAL)
    assert "TechFlow Solutions" in response_inv.answer


def test_multi_document_contradiction_detection():
    """
    Sprint 5: Verifies that when multiple documents in a packet assert
    conflicting values for the same key, RAG detects the contradiction,
    returns AnswerStatus.CONTRADICTION, identifies both conflicting documents,
    and cites evidence from both.
    """
    engine = DocumentRAGEngine()

    # Invoice claims Total Amount is INR 50,000
    inv_chunks = DocumentChunkBuilder.from_key_values(
        document_id="inv_alpha_01",
        kv_pairs=[{"key": "Total Amount", "value": "INR 50,000.00", "page_number": 1}],
        packet_id="packet_mismatch_01",
    )
    # Purchase Order claims Total Amount is INR 45,000
    po_chunks = DocumentChunkBuilder.from_key_values(
        document_id="po_alpha_01",
        kv_pairs=[{"key": "Total Amount", "value": "INR 45,000.00", "page_number": 1}],
        packet_id="packet_mismatch_01",
    )

    engine.index_chunks(inv_chunks + po_chunks)

    response = engine.answer_query(
        query="What is the total amount?",
        packet_id="packet_mismatch_01",
        top_k=5,
    )

    assert response.status == AnswerStatus.CONTRADICTION
    assert "Conflict detected" in response.answer
    assert "inv_alpha_01" in response.answer
    assert "po_alpha_01" in response.answer
    assert "50,000.00" in response.answer
    assert "45,000.00" in response.answer

    # Must contain citations for both conflicting documents
    cited_docs = {c.document_id for c in response.citations}
    assert "inv_alpha_01" in cited_docs
    assert "po_alpha_01" in cited_docs
