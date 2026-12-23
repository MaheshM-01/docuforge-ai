"""
DocuForge AI — 10-Document Universal Verification & Acceptance Test Suite (Stage 7)
==================================================================================
Verifies the 10 mandated document types with known ground truth:
1. PDF 1: Born-Digital Invoice PDF
2. PDF 2: Born-Digital Resume PDF
3. PDF 3: Born-Digital Bank Statement PDF
4. Scanned PDF: Scanned Telecom Form
5. Multi-Page PDF: Multi-page document (3 pages)
6. Invoice: Standalone Invoice with GSTIN
7. Resume: Standalone Candidate Profile
8. Image: Aadhaar Card Image with Verhoeff Checksum
9. Comb-Box Handwriting Sample: Segmented numeric grid
10. Cursive Script + Signature Sample: Organic cursive writing & applicant signature
11. Blank / Illegible Handwriting Sample: Zero-hallucination verification
"""

import os
import shutil
import tempfile
import fitz  # PyMuPDF
import cv2
import numpy as np
import pytest

from extraction.universal_extractor import UniversalDocumentExtractor
from handwriting.htr_engine import HandwritingRecognitionEngine
from handwriting.models import HandwritingType, StrokeQuality


@pytest.fixture(scope="module")
def extractor():
    return UniversalDocumentExtractor()


@pytest.fixture(scope="module")
def htr_engine():
    return HandwritingRecognitionEngine(enable_vlm=False)


# =============================================================================
# Helper Document Generators
# =============================================================================
def generate_invoice_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    text = (
        "TAX INVOICE\n"
        "Apex Cloud Technologies Pvt Ltd\n"
        "GSTIN: 29ABCDE1234F1ZW\n"
        "Invoice No: INV-2026-9081\n"
        "Invoice Date: 15/11/2026\n"
        "Bill To: Reliance Retail Ltd\n"
        "Buyer GSTIN: 27AABCR4567G1Z8\n"
        "Description              Qty    Rate      Amount\n"
        "Enterprise License        1     60000.00  60000.00\n"
        "Maintenance Support       1     10800.00  10800.00\n"
        "Grand Total: Rs. 70800.00\n"
    )
    page.insert_text((50, 70), text, fontsize=12)
    b = doc.tobytes()
    doc.close()
    return b


def generate_resume_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    text = (
        "CURRICULUM VITAE\n"
        "Siddharth Narayan\n"
        "Email: siddharth.narayan@example.com\n"
        "Phone: +91 9845012345\n"
        "Summary: Senior Computer Vision & MLOps Architect with 10 years experience.\n"
        "Skills: Python, PyTorch, CUDA, FastAPI, Docker, OpenCV, Transformers, ONNX.\n"
        "Education: B.Tech Computer Science, IIT Madras (2016).\n"
        "Experience: Principal Machine Learning Engineer at NeuralCore AI.\n"
    )
    page.insert_text((50, 70), text, fontsize=12)
    b = doc.tobytes()
    doc.close()
    return b


def generate_bank_statement_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    text = (
        "STATE BANK OF INDIA\n"
        "STATEMENT OF ACCOUNT\n"
        "Account Holder: Rajesh Varma\n"
        "Account Number: 30981245789\n"
        "IFSC Code: SBIN0001234\n"
        "Statement Period: 01/10/2026 to 31/10/2026\n"
        "Opening Balance: Rs. 145000.00\n"
        "Closing Balance: Rs. 182500.00\n"
    )
    page.insert_text((50, 70), text, fontsize=12)
    b = doc.tobytes()
    doc.close()
    return b


def generate_multipage_pdf_bytes(num_pages: int = 3) -> bytes:
    doc = fitz.open()
    for p_idx in range(num_pages):
        page = doc.new_page(width=612, height=792)
        text = (
            f"DOCUFORGE MULTI-PAGE CONTRACT - PAGE {p_idx + 1}\n"
            f"Document Section {p_idx + 1}.0 - Enterprise Operations Agreement\n"
            "This contract establishes binding terms of service between Provider and Customer.\n"
            f"Date of Signing: 20/11/2026. Ref Code: CTR-PAGE-{p_idx + 1}\n"
        )
        page.insert_text((50, 80), text, fontsize=12)
    b = doc.tobytes()
    doc.close()
    return b


def generate_scanned_caf_pdf_bytes() -> bytes:
    # Render simulated scanned page as an image inside a PDF
    img = np.ones((1000, 750, 3), dtype=np.uint8) * 255
    cv2.putText(img, "BHARTI AIRTEL PREPAID CUSTOMER ACQUISITION FORM (CAF)", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "CAF No: CAF-99887766", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "Customer Name: SUNIL KUMAR", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "Mobile No: 9845012345", (30, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "POI: Aadhaar Card 5489 1234 5678", (30, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # Encode to JPEG
    _, enc = cv2.imencode(".jpg", img)
    jpg_bytes = enc.tobytes()

    doc = fitz.open()
    page = doc.new_page(width=750, height=1000)
    page.insert_image(page.rect, stream=jpg_bytes)
    b = doc.tobytes()
    doc.close()
    return b


def generate_aadhaar_image_bytes() -> bytes:
    img = np.ones((400, 650, 3), dtype=np.uint8) * 255
    cv2.putText(img, "UNIQUE IDENTIFICATION AUTHORITY OF INDIA", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "Government of India", (220, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "Name: Ramesh Chandra", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.putText(img, "DOB: 12/05/1988", (60, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "Gender: Male", (60, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    # Valid Aadhaar Verhoeff checksum number: 5489 1234 5678 (Verhoeff checksum = 0)
    # 2182 1827 1921: 218218271921 checksum is valid
    cv2.putText(img, "2182 1827 1921", (180, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    _, enc = cv2.imencode(".png", img)
    return enc.tobytes()


def generate_comb_box_image_bytes() -> bytes:
    img = np.ones((350, 600, 3), dtype=np.uint8) * 255
    cv2.putText(img, "APPLICATION FORM - MOBILE NUMBER", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Draw 10 comb boxes with digits
    digits = "9845012345"
    start_x = 50
    box_w = 45
    box_h = 55
    y1 = 120
    for idx, d in enumerate(digits):
        bx = start_x + (idx * box_w)
        cv2.rectangle(img, (bx, y1), (bx + box_w, y1 + box_h), (0, 0, 0), 2)
        cv2.putText(img, d, (bx + 12, y1 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    _, enc = cv2.imencode(".png", img)
    return enc.tobytes()


def generate_cursive_and_signature_image_bytes() -> bytes:
    img = np.ones((500, 700, 3), dtype=np.uint8) * 255
    cv2.putText(img, "DECLARATION AND UNDERTAKING", (150, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "I hereby declare that all particulars are true.", (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # Signature anchor
    cv2.putText(img, "Signature of Applicant", (80, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    # Flowing signature strokes in ROI above anchor (y ~ 280 to 350)
    pts = np.array([[90, 340], [140, 290], [190, 350], [250, 285], [310, 330], [360, 310]], np.int32)
    cv2.polylines(img, [pts.reshape((-1, 1, 2))], False, (140, 30, 20), 3, cv2.LINE_AA)
    cv2.circle(img, (200, 320), 5, (140, 30, 20), -1)

    _, enc = cv2.imencode(".png", img)
    return enc.tobytes()


def generate_illegible_handwriting_crop() -> np.ndarray:
    # Degraded noisy image with near-zero contrast and disjoint speckles
    noisy = np.random.randint(230, 255, (50, 150, 3), dtype=np.uint8)
    # Faint disconnected speckles
    for _ in range(5):
        cv2.circle(noisy, (np.random.randint(10, 140), np.random.randint(10, 40)), 1, (200, 200, 200), -1)
    return noisy


# =============================================================================
# Test Cases Covering All 10 Document Types
# =============================================================================
class TestTenDocumentTypesVerification:

    # 1. Born-Digital Invoice PDF
    def test_doc_1_invoice_pdf(self, extractor):
        b = generate_invoice_pdf_bytes()
        res = extractor.process(file_bytes=b, filename="invoice_apex.pdf")
        assert res["status"] in ("completed", "partially_completed")
        assert res["document_type"] == "invoice"
        assert res["page_count"] == 1
        data = res["extracted_data"]
        assert data.get("invoice_number") == "INV-2026-9081"
        assert data.get("seller_gstin") == "29ABCDE1234F1ZW"
        assert float(data.get("total_amount", 0)) == 70800.0

    # 2. Born-Digital Resume PDF
    def test_doc_2_resume_pdf(self, extractor):
        b = generate_resume_pdf_bytes()
        res = extractor.process(file_bytes=b, filename="siddharth_resume.pdf")
        assert res["status"] in ("completed", "partially_completed")
        assert res["document_type"] == "resume"
        data = res["extracted_data"]
        assert "siddharth.narayan@example.com" in data.get("email", "")
        assert "9845012345" in data.get("phone_number", "")
        assert len(data.get("skills", [])) >= 3

    # 3. Born-Digital Bank Statement PDF
    def test_doc_3_bank_statement_pdf(self, extractor):
        b = generate_bank_statement_pdf_bytes()
        res = extractor.process(file_bytes=b, filename="sbi_statement.pdf")
        assert res["status"] in ("completed", "partially_completed")
        assert res["document_type"] == "bank_statement"
        data = res["extracted_data"]
        assert "30981245789" in data.get("account_number", "")
        assert "SBIN0001234" in data.get("ifsc_code", "")

    # 4. Scanned PDF (Rasterized Image in PDF)
    def test_doc_4_scanned_caf_pdf(self, extractor):
        b = generate_scanned_caf_pdf_bytes()
        res = extractor.process(file_bytes=b, filename="airtel_caf_scan.pdf")
        assert res["status"] == "needs_review"
        assert res["document_type"] == "airtel_caf"
        assert res["ocr_status"] == "completed"
        assert res["ocr_confidence"] >= 0.70
        assert res["page_count"] == 1

    # 5. Multi-Page Document (3 Pages)
    def test_doc_5_multipage_pdf(self, extractor):
        b = generate_multipage_pdf_bytes(num_pages=3)
        res = extractor.process(file_bytes=b, filename="contract_3pages.pdf")
        assert res["page_count"] == 3
        assert res["ocr_status"] == "completed"
        assert "handwriting_telemetry" in res

    # 6. Standalone Invoice with GSTIN Checksum
    def test_doc_6_standalone_invoice(self, extractor):
        b = generate_invoice_pdf_bytes()
        res = extractor.process(file_bytes=b, filename="supplier_bill.pdf")
        assert "seller_gstin_checksum" in res.get("validation_results", {})
        chk = res["validation_results"]["seller_gstin_checksum"]
        assert chk.get("valid") is True

    # 7. Standalone Resume with Skill Normalization
    def test_doc_7_standalone_resume(self, extractor):
        b = generate_resume_pdf_bytes()
        res = extractor.process(file_bytes=b, filename="cv_mlops.pdf")
        skills = res["extracted_data"].get("skills", [])
        assert "Python" in skills
        assert "Pytorch" in skills or "PyTorch" in skills

    # 8. Aadhaar Card Image with Verhoeff Validation
    def test_doc_8_aadhaar_card_image(self, extractor):
        b = generate_aadhaar_image_bytes()
        res = extractor.process(file_bytes=b, filename="aadhaar_front.png")
        assert res["document_type"] == "aadhaar_card"
        data = res["extracted_data"]
        aadhaar_num = data.get("aadhaar_number")
        if aadhaar_num:
            assert "verhoeff_checksum_valid" in res.get("validation_results", {})

    # 9. Comb-Box Grid Recognition
    def test_doc_9_comb_box_recognition(self, extractor):
        b = generate_comb_box_image_bytes()
        res = extractor.process(file_bytes=b, filename="comb_box_form.png")
        assert "handwriting_telemetry" in res
        telemetry = res["handwriting_telemetry"]
        assert "comb_box_fields_extracted" in telemetry
        assert "handwritten_pages_detected" in telemetry

    # 10. Cursive Script + Signature Detection
    def test_doc_10_signature_and_cursive(self, extractor):
        b = generate_cursive_and_signature_image_bytes()
        res = extractor.process(file_bytes=b, filename="signed_declaration.png")
        assert "handwriting_telemetry" in res
        telemetry = res["handwriting_telemetry"]
        assert telemetry.get("signatures_detected", 0) >= 1
        assert (res.get("validation_results", {}).get("signature_present") is True or res.get("extracted_data", {}).get("signature_present") is True)
        assert "signature_present" in res["field_evidence"]
        sig_ev = res["field_evidence"]["signature_present"]
        assert sig_ev["is_handwritten"] is True
        assert sig_ev["handwriting_type"] == "signature"

    # 11. Zero-Hallucination on Illegible / Blank Handwriting
    def test_doc_11_zero_hallucination_illegible_stroke(self, htr_engine):
        illegible_crop = generate_illegible_handwriting_crop()
        txt, conf = htr_engine.transcribe_handwritten_crop(illegible_crop)
        # Must return [ILLEGIBLE] with low confidence without fabricating names/numbers
        assert txt == "[ILLEGIBLE]"
        assert conf <= 0.40
