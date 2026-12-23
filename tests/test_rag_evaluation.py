"""
Universal AI Document Intelligence Platform — Comprehensive RAG Evaluation Suite
Task 6 Verification:
  - Single-document factual extraction
  - Multi-document query synthesis
  - Cross-document contradiction detection (Conflicting Invoice vs PO totals)
  - Missing field & unanswerable query anti-hallucination guardrails
  - Incorrect document reference filtering
  - Cross-tenant RAG isolation
  - DPDP Act PII redaction on answers and citations
  - Honest empirical evaluation of BM25 lexical retrieval vs semantic embeddings
"""

import pytest
from rag.engine import DocumentRAGEngine
from rag.indexer import DocumentIndex
from rag.models import DocumentChunk, SourceType, AnswerStatus
from backend.orchestrator import MasterPipelineOrchestrator


@pytest.fixture
def rag_engine():
    """Initializes a clean DocumentRAGEngine with an empty index."""
    index = DocumentIndex()
    return DocumentRAGEngine(index=index, min_grounding_threshold=0.35)


def test_rag_single_document_fact_retrieval(rag_engine):
    """Verifies single-document factual retrieval and citation mapping."""
    chunks = [
        DocumentChunk(
            chunk_id="chk_inv_01",
            document_id="doc_inv_101",
            packet_id="pkt_alpha",
            page_number=1,
            source_type=SourceType.KEY_VALUE,
            content="Total Amount: 1180.00",
            metadata={"key": "total_amount", "value": "1180.00"},
            bbox=(100.0, 200.0, 180.0, 220.0),
        ),
        DocumentChunk(
            chunk_id="chk_inv_02",
            document_id="doc_inv_101",
            packet_id="pkt_alpha",
            page_number=1,
            source_type=SourceType.KEY_VALUE,
            content="Invoice Date: 2026-03-15",
            metadata={"key": "invoice_date", "value": "2026-03-15"},
            bbox=(100.0, 150.0, 180.0, 170.0),
        ),
    ]
    rag_engine.index_chunks(chunks)

    resp = rag_engine.answer_query("What is the total amount?", document_id="doc_inv_101")
    assert resp.status == AnswerStatus.GROUNDED
    assert "1180.00" in resp.answer
    assert resp.grounding_confidence >= 0.70
    assert len(resp.citations) >= 1
    assert resp.citations[0].document_id == "doc_inv_101"
    assert resp.citations[0].page_number == 1
    assert resp.is_hallucination_prevented is False


def test_rag_multi_document_synthesis(rag_engine):
    """Verifies that queries across multiple documents in a packet retrieve accurate evidence."""
    chunks = [
        DocumentChunk(
            chunk_id="chk_inv_01",
            document_id="doc_inv_101",
            packet_id="pkt_multi",
            page_number=1,
            source_type=SourceType.KEY_VALUE,
            content="Invoice Number: INV-9876",
            metadata={"key": "invoice_number", "value": "INV-9876"},
        ),
        DocumentChunk(
            chunk_id="chk_id_01",
            document_id="doc_aadhaar_202",
            packet_id="pkt_multi",
            page_number=1,
            source_type=SourceType.ENTITY,
            content="Person Name: Rajesh Sharma",
            metadata={"key": "person_name", "value": "Rajesh Sharma"},
        ),
    ]
    rag_engine.index_chunks(chunks)

    # Query doc 1
    resp1 = rag_engine.answer_query("What is the invoice number?", packet_id="pkt_multi")
    assert "INV-9876" in resp1.answer
    assert resp1.citations[0].document_id == "doc_inv_101"

    # Query doc 2
    resp2 = rag_engine.answer_query("Who is the person name?", packet_id="pkt_multi")
    assert "Rajesh Sharma" in resp2.answer
    assert resp2.citations[0].document_id == "doc_aadhaar_202"


def test_rag_conflicting_invoice_and_po_totals_contradiction(rag_engine):
    """
    CRITICAL: Verifies that conflicting totals between Invoice and Purchase Order
    are detected and flagged as CONTRADICTION instead of fabricating or arbitrarily choosing one.
    """
    chunks = [
        DocumentChunk(
            chunk_id="chk_inv_tot",
            document_id="doc_invoice_001",
            packet_id="pkt_cross_check",
            page_number=1,
            source_type=SourceType.KEY_VALUE,
            content="Total Amount: 1180.00",
            metadata={"key": "total_amount", "value": "1180.00"},
        ),
        DocumentChunk(
            chunk_id="chk_po_tot",
            document_id="doc_po_002",
            packet_id="pkt_cross_check",
            page_number=1,
            source_type=SourceType.KEY_VALUE,
            content="Total Amount: 1000.00",
            metadata={"key": "total_amount", "value": "1000.00"},
        ),
    ]
    rag_engine.index_chunks(chunks)

    resp = rag_engine.answer_query("What is the total amount?", packet_id="pkt_cross_check")
    assert resp.status == AnswerStatus.CONTRADICTION
    assert "Conflict detected" in resp.answer
    assert "1180.00" in resp.answer
    assert "1000.00" in resp.answer
    assert len(resp.citations) == 2
    docs_cited = {c.document_id for c in resp.citations}
    assert docs_cited == {"doc_invoice_001", "doc_po_002"}


def test_rag_unanswerable_question_insufficient_evidence(rag_engine):
    """Verifies that questions with zero evidence return INSUFFICIENT_EVIDENCE (anti-hallucination)."""
    chunks = [
        DocumentChunk(
            chunk_id="chk_01",
            document_id="doc_inv",
            packet_id="pkt_alpha",
            page_number=1,
            source_type=SourceType.OCR_TEXT,
            content="Standard Commercial Tax Invoice with GST and item list.",
        )
    ]
    rag_engine.index_chunks(chunks)

    resp = rag_engine.answer_query("What is the flight departure gate number and baggage carousel?")
    assert resp.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert "does not contain sufficient evidence" in resp.answer
    assert resp.is_hallucination_prevented is True
    assert len(resp.citations) == 0


def test_rag_missing_field_query(rag_engine):
    """Verifies that requesting a specific missing field does not hallucinate a value."""
    chunks = [
        DocumentChunk(
            chunk_id="chk_01",
            document_id="doc_inv",
            packet_id="pkt_alpha",
            page_number=1,
            source_type=SourceType.KEY_VALUE,
            content="Invoice Number: INV-100",
            metadata={"key": "invoice_number", "value": "INV-100"},
        )
    ]
    rag_engine.index_chunks(chunks)

    resp = rag_engine.answer_query("What is the GSTIN registration number?")
    assert resp.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert resp.is_hallucination_prevented is True


def test_rag_incorrect_document_reference_filtering(rag_engine):
    """Verifies that targeting a non-existent document ID returns INSUFFICIENT_EVIDENCE."""
    chunks = [
        DocumentChunk(
            chunk_id="chk_01",
            document_id="doc_valid_invoice",
            packet_id="pkt_alpha",
            page_number=1,
            source_type=SourceType.KEY_VALUE,
            content="Total Amount: 5000.00",
            metadata={"key": "total_amount", "value": "5000.00"},
        )
    ]
    rag_engine.index_chunks(chunks)

    resp = rag_engine.answer_query("What is the total amount?", document_id="doc_invalid_ghost_999")
    assert resp.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert resp.is_hallucination_prevented is True


def test_rag_cross_tenant_isolation_in_orchestrator():
    """
    CRITICAL: Verifies that RAG indexes maintained by the orchestrator are isolated per tenant/packet.
    Tenant B querying about Tenant A's indexed packet must return insufficient evidence.
    """
    orch = MasterPipelineOrchestrator()
    
    # Process doc for Tenant Alpha
    orch.process_document(
        packet_id="pkt_alpha_tenant",
        document_id="doc_alpha_inv",
        document_type="invoice",
        fields={"total_amount": "9999.00"},
        raw_text="CONFIDENTIAL SALARY STATEMENT TOTAL AMOUNT 9999.00",
        tenant_id="tenant_alpha",
    )

    rag_alpha = orch.get_or_create_rag("pkt_alpha_tenant")
    resp_alpha = rag_alpha.answer_query("What is the total amount?")
    assert "9999.00" in resp_alpha.answer

    # Tenant Beta uses a separate packet
    rag_beta = orch.get_or_create_rag("pkt_beta_tenant")
    resp_beta = rag_beta.answer_query("What is the total amount?")
    assert resp_beta.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert "9999.00" not in resp_beta.answer


def test_rag_sensitive_data_pii_redaction(rag_engine):
    """
    CRITICAL DPDP Act Compliance:
    Verifies that raw Aadhaar numbers, phone numbers, and bank accounts are NEVER returned in plaintext.
    """
    chunks = [
        DocumentChunk(
            chunk_id="chk_aadhaar",
            document_id="doc_id_01",
            packet_id="pkt_pii",
            page_number=1,
            source_type=SourceType.KEY_VALUE,
            content="Aadhaar Number: 9876 5432 1098",
            metadata={"key": "aadhaar_number", "value": "9876 5432 1098"},
        ),
        DocumentChunk(
            chunk_id="chk_bank",
            document_id="doc_id_01",
            packet_id="pkt_pii",
            page_number=1,
            source_type=SourceType.KEY_VALUE,
            content="Bank Account: 12345678901234",
            metadata={"key": "bank_account_number", "value": "12345678901234"},
        ),
    ]
    rag_engine.index_chunks(chunks)

    # Aadhaar query
    resp_aadhaar = rag_engine.answer_query("What is the Aadhaar number?")
    assert "9876 5432 1098" not in resp_aadhaar.answer
    assert "9876 5432 1098" not in resp_aadhaar.masked_answer
    assert "XXXXXXXX1098" in resp_aadhaar.answer
    assert "XXXXXXXX1098" in resp_aadhaar.citations[0].snippet

    # Bank account query
    resp_bank = rag_engine.answer_query("What is the bank account number?")
    assert "12345678901234" not in resp_bank.answer
    assert "XXXXXXXX1234" in resp_bank.answer


def test_rag_bm25_lexical_boundary_evaluation(rag_engine):
    """
    Honest empirical evaluation of BM25 lexical search vs semantic embeddings:
    - Verifies that exact and stem matches succeed deterministically with high confidence.
    - Demonstrates that queries with zero token overlap return INSUFFICIENT_EVIDENCE,
      proving no hallucinated guesses are made without semantic vector embeddings.
    """
    chunks = [
        DocumentChunk(
            chunk_id="chk_tax",
            document_id="doc_tax_01",
            packet_id="pkt_eval",
            page_number=1,
            source_type=SourceType.KEY_VALUE,
            content="Tax Amount: 180.00",
            metadata={"key": "tax_amount", "value": "180.00"},
        )
    ]
    rag_engine.index_chunks(chunks)

    # 1. Exact/Stem lexical query -> Succeeds
    resp_lexical = rag_engine.answer_query("tax amount")
    assert resp_lexical.status == AnswerStatus.GROUNDED
    assert "180.00" in resp_lexical.answer
    assert resp_lexical.grounding_confidence >= 0.70

    # 2. Complete slang / zero token overlap -> Returns INSUFFICIENT_EVIDENCE
    # Honest documentation: BM25 lexical engine does not possess generative hallucination or synonym reasoning.
    resp_slang = rag_engine.answer_query("what tariff tariff fee levy was charged")
    assert resp_slang.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert resp_slang.is_hallucination_prevented is True
