"""
Universal AI Document Intelligence Platform — Production Benchmarking & Real-World Verification
Sprint 6 Implementation:
  - Real document lifecycle verification using data/samples/airtel_caf_sample.jpg
  - Synthetic born-digital PDF invoice and PO generation via PyMuPDF vector path
  - End-to-end latency accounting, peak memory profiling via tracemalloc, and accuracy checks
"""

import time
import tracemalloc
from pathlib import Path
from decimal import Decimal
import fitz  # PyMuPDF
import pytest

from backend.orchestrator import MasterPipelineOrchestrator, PipelineResult
from validation.models import ComplianceVerdict, ValidationStatus
from rag.models import AnswerStatus


@pytest.fixture
def orchestrator():
    return MasterPipelineOrchestrator()


def test_real_sample_airtel_caf_complete_pipeline(orchestrator):
    """
    Sprint 6: Evaluates complete end-to-end execution on real document
    'data/samples/airtel_caf_sample.jpg' and validates all intermediate and final artifacts.
    """
    caf_path = Path("data/samples/airtel_caf_sample.jpg")
    assert caf_path.exists(), "Sample document airtel_caf_sample.jpg must exist"

    t0 = time.perf_counter()
    res: PipelineResult = orchestrator.process_file(
        file_path=caf_path,
        packet_id="pkt_caf_bench_01",
        document_type="invoice",
    )
    elapsed_sec = time.perf_counter() - t0

    # 1. Ingestion Artifacts
    assert res.ingestion_result is not None
    assert len(res.ingestion_result.metadata.sha256_hash) == 64
    assert len(res.ingestion_result.pages) >= 1
    page0 = res.ingestion_result.pages[0]
    assert page0.page_number == 1
    assert page0.image_path.exists()

    # 2. Preprocessing Artifacts
    assert len(res.preprocessed_pages) >= 1
    prep0 = res.preprocessed_pages[0]
    assert prep0.processed_image_path.exists()
    assert prep0.final_quality is not None
    assert prep0.final_quality.composite_score > 0

    # 3. OCR Artifacts
    assert len(res.ocr_results) >= 1
    ocr0 = res.ocr_results[0]
    assert len(ocr0.words) > 0
    assert ocr0.orientation is not None

    # 4. Extraction Artifacts
    assert len(res.extraction_results) >= 1
    ext0 = res.extraction_results[0]
    assert len(ext0.tables) >= 1
    assert len(ext0.comb_fields) >= 1
    assert len(ext0.checkboxes) >= 1

    # 5. Validation Artifacts
    assert res.validation_report is not None
    assert res.decision in (ComplianceVerdict.PASS, ComplianceVerdict.FAIL, ComplianceVerdict.MANUAL_REVIEW)

    # 6. Human Review Enqueue
    if res.decision in (ComplianceVerdict.FAIL, ComplianceVerdict.MANUAL_REVIEW):
        assert res.review_task is not None
        assert res.review_task.document_id == res.document_id

    # 7. Knowledge Graph Registration
    graph = orchestrator.get_or_create_graph(res.packet_id)
    doc_node_id = f"doc_{res.document_id}"
    assert doc_node_id in graph.nodes_dict

    # 8. RAG Search & Question Answering
    rag = orchestrator.get_or_create_rag(res.packet_id)
    rag_resp = rag.answer_query(
        query="APG5152347",
        packet_id=res.packet_id,
    )
    assert rag_resp.status in (AnswerStatus.GROUNDED, AnswerStatus.PARTIAL)
    assert len(rag_resp.citations) >= 1

    print(f"\n[BENCHMARK] airtel_caf_sample.jpg processed in {elapsed_sec:.2f}s")


def test_born_digital_pdf_pipeline_fast_path(tmp_path, orchestrator):
    """
    Sprint 6: Evaluates born-digital PDF vector text fast-path with zero neural OCR overhead.
    Verifies 100% accurate entity extraction, financial reconciliation, and PASS verdict.
    """
    # 1. Generate compliant Born-Digital PDF Invoice
    pdf_path = tmp_path / "compliant_invoice.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4

    # Add text with valid PAN, GSTIN, and arithmetic
    page.insert_text(fitz.Point(50, 60), "TAX INVOICE")
    page.insert_text(fitz.Point(50, 90), "Invoice Number: INV-2026-BORN")
    page.insert_text(fitz.Point(50, 115), "Invoice Date: 2026-06-15")
    page.insert_text(fitz.Point(50, 140), "PAN: ABCPS1234F")
    page.insert_text(fitz.Point(50, 165), "GSTIN: 27ABCPS1234F1ZX")
    page.insert_text(fitz.Point(50, 190), "Subtotal Amount: 1000.00")
    page.insert_text(fitz.Point(50, 215), "Tax Amount: 180.00")
    page.insert_text(fitz.Point(50, 240), "Total Amount: 1180.00")
    doc.save(str(pdf_path))
    doc.close()

    # 2. Process via Master Orchestrator
    res = orchestrator.process_file(
        file_path=pdf_path,
        packet_id="pkt_digital_001",
        document_type="invoice",
    )

    assert res.decision == ComplianceVerdict.PASS
    assert len(res.validation_report.findings) == 0
    assert res.extracted_fields.get("pan_number") == "ABCPS1234F"
    assert res.extracted_fields.get("gstin") == "27ABCPS1234F1ZX"
    assert res.extracted_fields.get("total_amount") == "1180.00"

    # Query RAG
    rag = orchestrator.get_or_create_rag("pkt_digital_001")
    rag_ans = rag.answer_query("What is the invoice number?", packet_id="pkt_digital_001")
    assert rag_ans.status == AnswerStatus.GROUNDED
    assert "INV-2026-BORN" in rag_ans.answer


def test_performance_latency_and_memory_benchmarking(tmp_path, orchestrator):
    """
    Sprint 6: Records memory consumption and execution latency per page.
    Asserts throughput and memory safety boundaries.
    """
    # Create test document
    pdf_path = tmp_path / "benchmark_test_doc.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(fitz.Point(50, 70), "Invoice Number: INV-BENCH-99")
    page.insert_text(fitz.Point(50, 95), "PAN: ABCPS1234F")
    page.insert_text(fitz.Point(50, 120), "Total Amount: 500.00")
    doc.save(str(pdf_path))
    doc.close()

    tracemalloc.start()
    t_start = time.perf_counter()

    res = orchestrator.process_file(
        file_path=pdf_path,
        packet_id="pkt_perf_bench",
        document_type="invoice",
    )

    t_duration = time.perf_counter() - t_start
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_mb = peak_mem / (1024 * 1024)

    print(f"\n[BENCHMARK] Duration: {t_duration:.3f}s | Peak RAM: {peak_mb:.2f} MB")

    # Assert SLA and memory safety constraints
    assert t_duration < 15.0, f"Processing exceeded 15.0s SLA: {t_duration:.2f}s"
    assert peak_mb < 1000.0, f"Peak memory exceeded 1000MB limit: {peak_mb:.2f}MB"
    assert res.document_id is not None
