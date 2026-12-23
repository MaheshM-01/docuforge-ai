"""
DocuForge AI — Universal Customer Name Extraction & Validation Test Suite (Phase 4)
====================================================================================
Tests:
  1. Name preservation (exact spelling, word order, initials, hyphens, apostrophes, Unicode).
  2. Contamination rejection (father/mother/husband/guardian/retailer/operator labels).
  3. 5-layer validation logic (OCR evidence, crop revisit, layout, components, cross-doc conflict).
  4. Request isolation & backward-compatible API response contract.
  5. Manually verified 4-split blind benchmark metrics (Exact Match, CER, WER,
     Field Extraction Accuracy, Labeled Component Accuracy, False Verification Rate,
     Needs Review Rate, NOT_FOUND Rate, Cross-Document Conflict Detection Accuracy).
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytest

from app.models.document import BoundingBox, OCRLine
from extraction.name_engine import (
    CustomerNameExtractionResult,
    NameValidationStatus,
    UniversalCustomerNameEngine,
    preserve_and_clean_name,
)
from extraction.universal_extractor import UniversalDocumentExtractor
from ocr.rapid_engine import RapidOCREngine


FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "name_benchmark_dataset.json"


def _levenshtein(seq_a: List[str] | str, seq_b: List[str] | str) -> int:
    m, n = len(seq_a), len(seq_b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def compute_name_benchmark_metrics(dataset_path: Path = FIXTURE_PATH) -> Dict[str, Any]:
    """
    Runs UniversalCustomerNameEngine across all 4 benchmark splits and computes exact
    character, word, field, component, false-verification, needs-review, NOT_FOUND,
    and cross-document conflict metrics with explicit sample counts.
    """
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    samples = raw["samples"]
    engine = UniversalCustomerNameEngine()
    ocr_engine: Optional[RapidOCREngine] = None

    split_buckets: Dict[str, List[Dict[str, Any]]] = {}
    for sample in samples:
        page_records: List[Dict[str, Any]] = []
        if "render_live_image" in sample:
            if ocr_engine is None:
                ocr_engine = RapidOCREngine()
            spec = sample["render_live_image"]
            img = np.full((spec["height"], spec["width"], 3), 255, dtype=np.uint8)
            for ln in spec["lines"]:
                cv2.putText(
                    img,
                    ln["text"],
                    (int(ln["x"]), int(ln["y"])),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    float(ln.get("scale", 0.85)),
                    (15, 15, 15),
                    int(ln.get("thickness", 2)),
                    cv2.LINE_AA,
                )
            ocr_res = ocr_engine.extract_text(img, page_number=1)
            page_records.append({
                "page_number": 1,
                "lines": ocr_res.lines,
                "low_confidence_lines": ocr_res.low_confidence_lines,
                "image": img,
                "width": spec["width"],
                "height": spec["height"],
            })
        else:
            for p in sample["pages"]:
                kept = [
                    OCRLine(
                        text=item["text"],
                        confidence=float(item["confidence"]),
                        page=int(p["page_number"]),
                        bbox=BoundingBox(
                            x1=item["bbox"][0],
                            y1=item["bbox"][1],
                            x2=item["bbox"][2],
                            y2=item["bbox"][3],
                        ),
                    )
                    for item in p.get("lines", [])
                ]
                low_c = [
                    OCRLine(
                        text=item["text"],
                        confidence=float(item["confidence"]),
                        page=int(p["page_number"]),
                        bbox=BoundingBox(
                            x1=item["bbox"][0],
                            y1=item["bbox"][1],
                            x2=item["bbox"][2],
                            y2=item["bbox"][3],
                        ),
                    )
                    for item in p.get("low_confidence_lines", [])
                ]
                page_records.append({
                    "page_number": int(p["page_number"]),
                    "lines": kept,
                    "low_confidence_lines": low_c,
                    "width": 1000.0,
                    "height": 1400.0,
                })

        res = engine.extract_and_validate(page_records=page_records, doc_type=sample["doc_type"])
        split_buckets.setdefault(sample["split"], []).append({
            "sample": sample,
            "result": res,
        })

    def _summarize(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        total = len(entries)
        with_expected_name = [e for e in entries if e["sample"]["expected_name"] is not None]
        neg_samples = [e for e in entries if e["sample"]["expected_name"] is None]
        labeled_comp_samples = [
            e for e in entries
            if isinstance(e["sample"].get("expected_components"), dict)
            and any(v is not None for v in e["sample"]["expected_components"].values())
        ]
        conflict_samples = [e for e in entries if e["sample"].get("cross_doc_conflict") is True]

        exact_matches = 0
        total_ref_chars = 0
        total_char_edits = 0
        total_ref_words = 0
        total_word_edits = 0
        field_extracted_non_empty = 0

        for e in with_expected_name:
            exp = e["sample"]["expected_name"]
            pred = e["result"].original_value or ""
            if pred == exp:
                exact_matches += 1
            if pred:
                field_extracted_non_empty += 1
            total_ref_chars += len(exp)
            total_char_edits += _levenshtein(exp, pred)
            exp_w = exp.split()
            pred_w = pred.split()
            total_ref_words += len(exp_w)
            total_word_edits += _levenshtein(exp_w, pred_w)

        comp_exact = 0
        for e in labeled_comp_samples:
            ec = e["sample"]["expected_components"]
            r = e["result"]
            if (r.first_name == ec.get("first_name")
                    and r.middle_name == ec.get("middle_name")
                    and r.last_name == ec.get("last_name")):
                comp_exact += 1

        verified_cnt = sum(1 for e in entries if e["result"].validation_status == NameValidationStatus.VERIFIED)
        false_verified_cnt = sum(
            1 for e in entries
            if e["result"].validation_status == NameValidationStatus.VERIFIED
            and (
                e["result"].original_value != e["sample"]["expected_name"]
                or e["sample"]["expected_status"] in ("NEEDS_REVIEW", "MISMATCH", "NOT_FOUND")
            )
        )
        needs_review_cnt = sum(1 for e in entries if e["result"].validation_status == NameValidationStatus.NEEDS_REVIEW)
        not_found_cnt = sum(1 for e in entries if e["result"].validation_status == NameValidationStatus.NOT_FOUND)
        conflict_detected_cnt = sum(
            1 for e in conflict_samples
            if e["result"].validation_status == NameValidationStatus.MISMATCH
        )
        neg_rejected_cnt = sum(
            1 for e in neg_samples
            if e["result"].validation_status == NameValidationStatus.NOT_FOUND
        )

        return {
            "total_samples": total,
            "named_samples": len(with_expected_name),
            "negative_samples": len(neg_samples),
            "labeled_component_samples": len(labeled_comp_samples),
            "conflict_samples": len(conflict_samples),
            "exact_name_match_accuracy": round(exact_matches / max(1, len(with_expected_name)), 4),
            "cer": round(total_char_edits / max(1, total_ref_chars), 4),
            "wer": round(total_word_edits / max(1, total_ref_words), 4),
            "customer_name_field_extraction_accuracy": round(
                (exact_matches + neg_rejected_cnt) / max(1, total), 4
            ),
            "name_component_accuracy": round(comp_exact / max(1, len(labeled_comp_samples)), 4) if labeled_comp_samples else None,
            "false_verification_rate": round(false_verified_cnt / max(1, total), 4),
            "verified_count": verified_cnt,
            "false_verified_count": false_verified_cnt,
            "needs_review_rate": round(needs_review_cnt / max(1, total), 4),
            "not_found_rate": round(not_found_cnt / max(1, total), 4),
            "cross_doc_conflict_detection_accuracy": (
                round(conflict_detected_cnt / len(conflict_samples), 4) if conflict_samples else None
            ),
        }

    all_entries = [item for lst in split_buckets.values() for item in lst]
    return {
        "overall": _summarize(all_entries),
        "by_split": {split: _summarize(lst) for split, lst in split_buckets.items()},
    }


# ==============================================================================
# Focused Unit Tests (Phases 1–3)
# ==============================================================================

def test_preserve_and_clean_preserves_initials_hyphens_apostrophes_and_unicode():
    cases = [
        ("K. V. Subramanian", "K. V. Subramanian"),
        ("Mary-Anne O'Connor", "Mary-Anne O'Connor"),
        ("राजेश कुमार शर्मा", "राजेश कुमार शर्मा"),
        ("J. R. Smith", "J. R. Smith"),
        ("Cher", "Cher"),
        (": Jean-Luc Picard ,", "Jean-Luc Picard"),
    ]
    for raw, expected in cases:
        cleaned, _ = preserve_and_clean_name(raw)
        assert cleaned == expected

    # Never strip Father/S/O prefixes into customer names
    for rel in ("Father's Name: Suresh Verma", "S/O Ramesh Rao", "Retailer Name: ABC Telecom", "As given in POI attached"):
        cleaned, _ = preserve_and_clean_name(rel)
        assert cleaned is None


def test_ambiguous_name_not_force_split_into_first_middle_last():
    engine = UniversalCustomerNameEngine()
    lines = [
        OCRLine(text="Customer Name: Cher", confidence=0.95, page=1, bbox=BoundingBox(50, 100, 320, 128)),
    ]
    res = engine.extract_and_validate([{"page_number": 1, "lines": lines, "low_confidence_lines": []}], doc_type="voter_id")
    assert res.original_value == "Cher"
    assert res.validation_status == NameValidationStatus.VERIFIED
    assert res.first_name is None
    assert res.last_name is None


def test_crop_revisit_called_on_low_confidence_and_retains_alternative_reading():
    engine = UniversalCustomerNameEngine()
    img = np.full((300, 700, 3), 255, dtype=np.uint8)
    low_line = OCRLine(
        text="Customer Name: R. Natarajan",
        confidence=0.61,
        page=1,
        bbox=BoundingBox(50, 100, 480, 132),
    )
    recheck_calls: List[Tuple[int, int]] = []

    def _mock_recheck(crop: np.ndarray) -> Optional[Tuple[str, float]]:
        recheck_calls.append(crop.shape[:2])
        return ("R. Natarajan", 0.90)

    res = engine.extract_and_validate(
        [{"page_number": 1, "lines": [], "low_confidence_lines": [low_line], "image": img}],
        doc_type="airtel_caf",
        ocr_recheck_fn=_mock_recheck,
    )
    assert len(recheck_calls) == 1
    assert res.original_value == "R. Natarajan"
    assert res.validation_status == NameValidationStatus.NEEDS_REVIEW
    assert any("crop_recheck:" in h for h in res.candidates[0].processing_history)


def test_universal_extractor_emits_structured_customer_name_validation_and_isolates_requests(monkeypatch):
    extractor = UniversalDocumentExtractor()
    monkeypatch.setattr(extractor.htr_engine, "analyze_page_handwriting", lambda **kw: {"signatures": [], "handwritten_fields": {}, "handwriting_evidence": {}})
    monkeypatch.setattr(extractor.egm_engine, "process_document_pages", lambda **kw: None)

    def _pdf_with_text(line_str: str) -> bytes:
        import fitz
        doc = fitz.open()
        page = doc.new_page(width=600, height=400)
        page.insert_text((50, 80), "Unique Identification Authority of India\nTo\n" + line_str + "\nS/O Mohan Rao\nDOB: 01/01/1990", fontsize=12)
        b = doc.tobytes()
        doc.close()
        return b

    res1 = extractor.process(_pdf_with_text("A. K. O'Connor-Rao"), filename="aadhaar_1.pdf")
    res2 = extractor.process(_pdf_with_text("Meera Deshmukh"), filename="aadhaar_2.pdf")

    cn1 = res1["extracted_data"]["customer_name_validation"]
    cn2 = res2["extracted_data"]["customer_name_validation"]
    assert cn1["original_value"] == "A. K. O'Connor-Rao"
    assert cn2["original_value"] == "Meera Deshmukh"
    assert res1["extracted_data"]["customer_name"] == "A. K. O'Connor-Rao"
    assert res2["extracted_data"]["customer_name"] == "Meera Deshmukh"
    assert res1["document_id"] != res2["document_id"]
    assert cn1["source"]["page_number"] == 1
    assert cn1["source"]["bounding_box"] is not None


# ==============================================================================
# Phase 2: Candidate Normalization, Safe Matching & Conflict Preservation Tests
# ==============================================================================

def test_phase2_unicode_accents_hyphens_apostrophes_and_word_order_preserved():
    engine = UniversalCustomerNameEngine()

    # 1. NFD vs NFC + Latin accents across Form & Proof (preserves original spelling & order)
    res_acc = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    OCRLine(text="Customer Name: José Álvarez", confidence=0.94, page=1, bbox=BoundingBox(50, 100, 420, 130)),
                ],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Government of India", confidence=0.96, page=2, bbox=BoundingBox(50, 40, 380, 70)),
                    OCRLine(text="Jose Alvarez", confidence=0.92, page=2, bbox=BoundingBox(50, 120, 340, 150)),
                    OCRLine(text="S/O Carlos Alvarez", confidence=0.92, page=2, bbox=BoundingBox(50, 160, 360, 188)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_acc.original_value == "José Álvarez"
    assert res_acc.cross_document_comparison["status"] == "EQUIVALENT_REPRESENTATION"
    assert res_acc.validation_status == NameValidationStatus.VERIFIED
    assert res_acc.cross_document_comparison["form_candidate"] == "José Álvarez"
    assert res_acc.cross_document_comparison["proof_candidate"] == "Jose Alvarez"

    # 2. Hyphens & apostrophes + reordered Form vs Proof never reverse original word order
    res_hyph = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    OCRLine(text="Customer Name: Mary-Anne O'Connor", confidence=0.95, page=1, bbox=BoundingBox(50, 100, 480, 130)),
                ],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Government of India", confidence=0.96, page=2, bbox=BoundingBox(50, 40, 380, 70)),
                    OCRLine(text="OConnor Mary Anne", confidence=0.90, page=2, bbox=BoundingBox(50, 120, 420, 150)),
                    OCRLine(text="DOB: 12/05/1988", confidence=0.93, page=2, bbox=BoundingBox(50, 160, 320, 188)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_hyph.original_value == "Mary-Anne O'Connor"
    assert res_hyph.cross_document_comparison["status"] == "TOKEN_ORDER_MATCH"
    assert res_hyph.validation_status == NameValidationStatus.VERIFIED
    assert res_hyph.ocr_confidence == 0.95
    assert res_hyph.validation_confidence >= 0.94

    # 3. Non-Latin Unicode (Devanagari / Telugu) preserves vowel matras and script tag
    telugu_clean, _ = preserve_and_clean_name("రాజేశ్వరి దేవి")
    assert telugu_clean == "రాజేశ్వరి దేవి"
    res_dev = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    OCRLine(text="Unique Identification Authority of India", confidence=0.95, page=1, bbox=BoundingBox(50, 40, 450, 70)),
                    OCRLine(text="राजेश कुमार शर्मा", confidence=0.91, page=1, bbox=BoundingBox(50, 120, 340, 150)),
                    OCRLine(text="DOB: 04/09/1990", confidence=0.94, page=1, bbox=BoundingBox(50, 165, 290, 195)),
                ],
                "low_confidence_lines": [],
            }
        ],
        doc_type="aadhaar_card",
    )
    assert res_dev.original_value == "राजेश कुमार शर्मा"
    assert "Devanagari" in res_dev.script_summary
    assert res_dev.validation_status == NameValidationStatus.NEEDS_REVIEW
    assert "SCRIPT_REQUIRES_VERIFICATION" in res_dev.validation_errors


def test_phase2_initials_missing_components_and_spelling_variations():
    engine = UniversalCustomerNameEngine()

    # 1. Reordered initial variation -> NEEDS_REVIEW (not auto-verified without confirmation)
    res_init = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    OCRLine(text="Customer Name: K. V. Subramanian", confidence=0.94, page=1, bbox=BoundingBox(50, 100, 460, 130)),
                ],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Government of India", confidence=0.96, page=2, bbox=BoundingBox(50, 40, 380, 70)),
                    OCRLine(text="Subramanian Krishnamurthy Venkata", confidence=0.92, page=2, bbox=BoundingBox(50, 120, 520, 150)),
                    OCRLine(text="S/O Krishnamurthy", confidence=0.92, page=2, bbox=BoundingBox(50, 160, 340, 188)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_init.original_value == "K. V. Subramanian"
    assert res_init.cross_document_comparison["status"] == "INITIAL_VARIATION"
    assert res_init.validation_status == NameValidationStatus.NEEDS_REVIEW
    assert any("INITIAL_VARIATION" in e for e in res_init.validation_errors)

    # 2. Missing component between Form & Proof -> NEEDS_REVIEW & both candidates retained
    res_missing = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    OCRLine(text="Customer Name: Suresh Kumar Reddy", confidence=0.93, page=1, bbox=BoundingBox(50, 100, 460, 130)),
                ],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Government of India", confidence=0.95, page=2, bbox=BoundingBox(50, 40, 380, 70)),
                    OCRLine(text="Suresh Reddy", confidence=0.91, page=2, bbox=BoundingBox(50, 120, 320, 150)),
                    OCRLine(text="S/O Venkata Reddy", confidence=0.90, page=2, bbox=BoundingBox(50, 160, 360, 188)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_missing.cross_document_comparison["status"] == "MISSING_COMPONENT_VARIATION"
    assert res_missing.validation_status == NameValidationStatus.NEEDS_REVIEW
    assert res_missing.validation_confidence < 0.75
    assert res_missing.cross_document_comparison["form_candidate"] == "Suresh Kumar Reddy"
    assert res_missing.cross_document_comparison["proof_candidate"] == "Suresh Reddy"

    # 3. Genuine minor spelling/OCR variation -> NEEDS_REVIEW (never silently overwritten)
    res_spell = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    OCRLine(text="Customer Name: Venkatesh Rao", confidence=0.92, page=1, bbox=BoundingBox(50, 100, 430, 130)),
                ],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Government of India", confidence=0.95, page=2, bbox=BoundingBox(50, 40, 380, 70)),
                    OCRLine(text="Venkatesha Rao", confidence=0.91, page=2, bbox=BoundingBox(50, 120, 420, 150)),
                    OCRLine(text="S/O Satyanarayana", confidence=0.91, page=2, bbox=BoundingBox(50, 160, 380, 188)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_spell.original_value == "Venkatesh Rao"
    assert res_spell.cross_document_comparison["status"] == "SPELLING_VARIATION"
    assert res_spell.validation_status == NameValidationStatus.NEEDS_REVIEW


def test_phase2_duplicate_candidates_provenance_channels_and_conflict_preservation():
    engine = UniversalCustomerNameEngine()
    p1_line = OCRLine(text="Customer Name: Meera Deshmukh", confidence=0.93, page=1, bbox=BoundingBox(50, 100, 430, 130))

    # Duplicate candidates from same method get merged cleanly; distinct channels (OCR, Spatial KV, EGM)
    # are compared ONLY when present and retain separate OCR / association / validation confidences.
    res_agree = engine.extract_and_validate(
        page_records=[{"page_number": 1, "lines": [p1_line], "low_confidence_lines": []}],
        doc_type="voter_id",
        parser_candidates=[
            {
                "value": "Meera Deshmukh",
                "page_number": 1,
                "bounding_box": {"x1": 50, "y1": 100, "x2": 430, "y2": 130},
                "ocr_confidence": 0.91,
                "association_confidence": 0.90,
                "field_label": "Customer Name",
                "document_source": "egm",
                "extraction_method": "egm_grounding",
            },
            {
                "value": "Meera  Deshmukh",
                "page_number": 1,
                "bounding_box": {"x1": 50, "y1": 100, "x2": 430, "y2": 130},
                "ocr_confidence": 0.95,
                "association_confidence": 0.90,
                "field_label": "Customer Name",
                "document_source": "egm",
                "extraction_method": "egm_grounding",
            },
        ],
        spatial_associations={
            "customer_name": {
                "value_text": "Meera Deshmukh",
                "label_text": "Customer Name",
                "page_number": 1,
                "value_bbox": {"x1": 210, "y1": 100, "x2": 430, "y2": 130},
                "association_score": 0.91,
                "confidence": 0.93,
                "direction": "inline",
            }
        },
    )
    assert res_agree.validation_status == NameValidationStatus.VERIFIED
    egm_cands = [c for c in res_agree.candidates if c.source.extraction_method == "egm_grounding"]
    assert len(egm_cands) == 1
    assert egm_cands[0].ocr_confidence == 0.95
    assert "duplicate_candidate_merged" in egm_cands[0].processing_history
    assert set(res_agree.cross_document_comparison["available_channels"]) == {"egm", "spatial_kv", "ocr"}
    assert res_agree.ocr_confidence != res_agree.association_confidence or res_agree.validation_confidence <= res_agree.ocr_confidence

    # Conflicting Form vs Proof + EGM provenance preserves all conflicting candidates -> MISMATCH
    res_conflict = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [OCRLine(text="Customer Name: Kavitha Venkat", confidence=0.94, page=1, bbox=BoundingBox(50, 100, 420, 130))],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Government of India", confidence=0.95, page=2, bbox=BoundingBox(50, 40, 380, 70)),
                    OCRLine(text="Sunitha Venkat", confidence=0.93, page=2, bbox=BoundingBox(50, 120, 380, 150)),
                    OCRLine(text="W/O Venkat Rao", confidence=0.92, page=2, bbox=BoundingBox(50, 160, 350, 188)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_conflict.validation_status == NameValidationStatus.MISMATCH
    assert res_conflict.cross_document_comparison["status"] == "MATERIAL_CONFLICT"
    assert res_conflict.validation_confidence <= 0.35
    preserved_vals = {c.original_value for c in res_conflict.candidates}
    assert "Kavitha Venkat" in preserved_vals
    assert "Sunitha Venkat" in preserved_vals


def test_phase2_negative_normalization_cannot_fabricate_matches():
    from validation.telecom_reconciliation import SyncMatchLevel, compare_names

    engine = UniversalCustomerNameEngine()

    # 1. Distinct names sharing common surname ('Ramesh Kumar' vs 'Suresh Kumar') MUST NOT match
    res_distinct = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [OCRLine(text="Customer Name: Ramesh Kumar", confidence=0.94, page=1, bbox=BoundingBox(50, 100, 400, 130))],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Government of India", confidence=0.95, page=2, bbox=BoundingBox(50, 40, 380, 70)),
                    OCRLine(text="Suresh Kumar", confidence=0.94, page=2, bbox=BoundingBox(50, 120, 360, 150)),
                    OCRLine(text="S/O Mohan Lal", confidence=0.92, page=2, bbox=BoundingBox(50, 160, 340, 188)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_distinct.cross_document_comparison["status"] == "MATERIAL_CONFLICT"
    assert res_distinct.validation_status == NameValidationStatus.MISMATCH

    # 2. Initial alone ('A.') against multi-word name ('Anil Sharma') or wrong initial ('R. Verma' vs 'Suresh Verma') must conflict
    res_bad_init = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [OCRLine(text="Customer Name: R. Verma", confidence=0.93, page=1, bbox=BoundingBox(50, 100, 360, 130))],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Government of India", confidence=0.95, page=2, bbox=BoundingBox(50, 40, 380, 70)),
                    OCRLine(text="Suresh Verma", confidence=0.93, page=2, bbox=BoundingBox(50, 120, 360, 150)),
                    OCRLine(text="S/O Prakash Verma", confidence=0.92, page=2, bbox=BoundingBox(50, 160, 360, 188)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_bad_init.cross_document_comparison["status"] == "MATERIAL_CONFLICT"
    assert res_bad_init.validation_status == NameValidationStatus.MISMATCH

    # 3. Distinct Devanagari names in telecom_reconciliation.compare_names MUST NOT collapse to "" == "" EXACT_MATCH
    lvl_hi, sc_hi, _ = compare_names("राजेश कुमार", "सुरेश वर्मा")
    assert lvl_hi == SyncMatchLevel.DISCREPANCY
    assert sc_hi < 0.60

    lvl_eq, sc_eq, _ = compare_names("राजेश कुमार", "राजेश कुमार")
    assert lvl_eq == SyncMatchLevel.EXACT_MATCH
    assert sc_eq == 1.0

    # 4. Missing/punctuation-only name must return INSUFFICIENT_EVIDENCE, never 0.95/1.0
    lvl_empty, sc_empty, _ = compare_names("---", "Ravi Kumar")
    assert lvl_empty == SyncMatchLevel.INSUFFICIENT_EVIDENCE
    assert sc_empty == 0.50


# ==============================================================================
# Phase 3: Evidence-Based Validation & Provenance Guardrail Tests
# ==============================================================================

def test_phase3_customer_vs_non_customer_and_similar_relative_names():
    engine = UniversalCustomerNameEngine()

    # 1. Correct customer label vs father/mother/guardian/nominee/retailer/dealer/agent/witness/signatory labels
    res_roles = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    OCRLine(text="Retailer Name: Kiran Agencies", confidence=0.96, page=1, bbox=BoundingBox(50, 50, 420, 78)),
                    OCRLine(text="Dealer Name: Vikram Distributors", confidence=0.95, page=1, bbox=BoundingBox(50, 90, 420, 118)),
                    OCRLine(text="Father's Name: Suresh Reddy", confidence=0.95, page=1, bbox=BoundingBox(50, 140, 400, 168)),
                    OCRLine(text="Mother's Name: Lakshmi Reddy", confidence=0.94, page=1, bbox=BoundingBox(50, 175, 400, 203)),
                    OCRLine(text="Customer Name: Surekha Reddy", confidence=0.92, page=1, bbox=BoundingBox(50, 220, 410, 248)),
                    OCRLine(text="Spouse Name: Ramesh Reddy", confidence=0.95, page=1, bbox=BoundingBox(50, 260, 400, 288)),
                    OCRLine(text="Guardian Name: Gopal Reddy", confidence=0.95, page=1, bbox=BoundingBox(50, 300, 400, 328)),
                    OCRLine(text="Nominee Name: Anitha Reddy", confidence=0.94, page=1, bbox=BoundingBox(50, 340, 400, 368)),
                    OCRLine(text="Agent Name: Praveen Kumar", confidence=0.95, page=1, bbox=BoundingBox(50, 380, 400, 408)),
                    OCRLine(text="Witness Name: Raju Nair", confidence=0.95, page=1, bbox=BoundingBox(50, 420, 400, 448)),
                    OCRLine(text="Authorized Signatory: Sanjay Gupta", confidence=0.96, page=1, bbox=BoundingBox(50, 460, 440, 488)),
                ],
                "low_confidence_lines": [],
            }
        ],
        doc_type="airtel_caf",
    )
    # Customer vs very similar relative name ('Surekha Reddy' vs 'Suresh Reddy' / 'Ramesh Reddy')
    assert res_roles.original_value == "Surekha Reddy"
    assert res_roles.validation_status == NameValidationStatus.VERIFIED

    # 2. Only Father/Retailer/Witness/Signatory present -> MUST NOT promote relative as customer
    res_only_rel = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    OCRLine(text="Father's Name: Suresh Reddy", confidence=0.97, page=1, bbox=BoundingBox(50, 140, 400, 168)),
                    OCRLine(text="Witness Name: Raju Nair", confidence=0.96, page=1, bbox=BoundingBox(50, 420, 400, 448)),
                    OCRLine(text="Authorized Signatory: Sanjay Gupta", confidence=0.96, page=1, bbox=BoundingBox(50, 460, 440, 488)),
                ],
                "low_confidence_lines": [],
            }
        ],
        doc_type="airtel_caf",
    )
    assert res_only_rel.validation_status == NameValidationStatus.NOT_FOUND
    assert res_only_rel.original_value is None


def test_phase3_bbox_association_and_confidence_decoupling():
    engine = UniversalCustomerNameEngine()

    # 1. Incorrect vertical bbox association (label at y=100..130, value far away at y=900..930)
    res_bad_bbox = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "width": 1000.0,
                "height": 1400.0,
                "lines": [
                    OCRLine(text="Customer Name", confidence=0.95, page=1, bbox=BoundingBox(50, 100, 220, 130)),
                    OCRLine(text="Arvind Swamy", confidence=0.96, page=1, bbox=BoundingBox(50, 900, 280, 930)),
                ],
                "low_confidence_lines": [],
            }
        ],
        doc_type="voter_id",
        spatial_associations={
            "customer_name": {
                "value_text": "Arvind Swamy",
                "label_text": "Customer Name",
                "page_number": 1,
                "label_bbox": {"x1": 50, "y1": 100, "x2": 220, "y2": 130},
                "value_bbox": {"x1": 50, "y1": 900, "x2": 280, "y2": 930},
                "association_score": 0.90,
                "confidence": 0.96,
                "direction": "vertical",
            }
        },
    )
    assert res_bad_bbox.ocr_confidence == 0.96  # high OCR confidence preserved
    assert res_bad_bbox.association_confidence <= 0.45  # misassociated bbox caught!
    assert res_bad_bbox.validation_status == NameValidationStatus.NEEDS_REVIEW
    assert "INCORRECT_BBOX_ASSOCIATION" in res_bad_bbox.validation_errors

    # 2. High OCR confidence (0.95) + weak/header-heuristic field association -> NEEDS_REVIEW
    res_high_ocr_weak_assoc = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "width": 1000.0,
                "height": 1400.0,
                "lines": [
                    OCRLine(text="Neha Kulkarni", confidence=0.95, page=1, bbox=BoundingBox(60, 80, 320, 115)),
                ],
                "low_confidence_lines": [],
            }
        ],
        doc_type="resume",
    )
    assert res_high_ocr_weak_assoc.ocr_confidence == 0.95
    assert res_high_ocr_weak_assoc.association_confidence == 0.68
    assert res_high_ocr_weak_assoc.validation_status == NameValidationStatus.NEEDS_REVIEW
    assert res_high_ocr_weak_assoc.validation_confidence == 0.68

    # 3. Low OCR confidence (0.61) + strong explicit customer label (0.95) -> NEEDS_REVIEW
    res_low_ocr_strong_lbl = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "width": 1000.0,
                "height": 1400.0,
                "lines": [],
                "low_confidence_lines": [
                    OCRLine(text="Customer Name: Vivek Anand", confidence=0.61, page=1, bbox=BoundingBox(50, 120, 440, 150)),
                ],
            }
        ],
        doc_type="airtel_caf",
    )
    assert res_low_ocr_strong_lbl.ocr_confidence == 0.61
    assert res_low_ocr_strong_lbl.association_confidence == 0.95
    assert res_low_ocr_strong_lbl.validation_status == NameValidationStatus.NEEDS_REVIEW
    assert res_low_ocr_strong_lbl.validation_confidence == 0.61


def test_phase3_multiple_same_page_candidates_missing_provenance_and_word_order_gating():
    engine = UniversalCustomerNameEngine()

    # 1. Missing evidence -> NOT_FOUND, confidence == 0.0
    res_missing = engine.extract_and_validate(
        page_records=[{"page_number": 1, "lines": [], "low_confidence_lines": []}],
        doc_type="airtel_caf",
    )
    assert res_missing.validation_status == NameValidationStatus.NOT_FOUND
    assert res_missing.validation_confidence == 0.0
    assert res_missing.original_value is None

    # 2. Missing OCR confidence & missing extraction_method provenance -> never high confidence match
    res_no_prov = engine.extract_and_validate(
        page_records=[{"page_number": 1, "width": 1000.0, "height": 1400.0, "lines": [], "low_confidence_lines": []}],
        doc_type="unknown_document",
        parser_candidates=[
            {
                "value": "Karan Mehta",
                "page_number": 1,
                "bounding_box": None,
                "ocr_confidence": 0.0,
                "association_confidence": 0.85,
                "field_label": "Customer Name",
                "extraction_method": "",
            }
        ],
    )
    assert res_no_prov.validation_status == NameValidationStatus.NEEDS_REVIEW
    assert res_no_prov.validation_confidence == 0.0
    assert "MISSING_OCR_CONFIDENCE" in res_no_prov.validation_errors

    # 3. Multiple conflicting candidate names on the same page -> preserves both, routes NEEDS_REVIEW
    res_multi = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    OCRLine(text="Customer Name: Asha Menon", confidence=0.92, page=1, bbox=BoundingBox(50, 120, 420, 150)),
                    OCRLine(text="Applicant Name: Deepa Pillai", confidence=0.91, page=1, bbox=BoundingBox(50, 200, 440, 230)),
                ],
                "low_confidence_lines": [],
            }
        ],
        doc_type="airtel_caf",
    )
    assert res_multi.validation_status == NameValidationStatus.NEEDS_REVIEW
    assert any("CONFLICTING_IN_DOC_CANDIDATES" in e for e in res_multi.validation_errors)
    assert {c.original_value for c in res_multi.candidates} >= {"Asha Menon", "Deepa Pillai"}

    # 4. Word-order variation WITHOUT sufficient independent Form evidence (low OCR 0.56 on Form vs 0.94 Proof)
    #    Proof must NOT mask weak Form evidence and elevate TOKEN_ORDER_MATCH to VERIFIED!
    res_weak_order = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [],
                "low_confidence_lines": [
                    OCRLine(text="Customer Name: Kumar Ravi", confidence=0.56, page=1, bbox=BoundingBox(50, 120, 380, 150)),
                ],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Government of India", confidence=0.95, page=2, bbox=BoundingBox(50, 40, 380, 70)),
                    OCRLine(text="Ravi Kumar", confidence=0.94, page=2, bbox=BoundingBox(50, 120, 300, 150)),
                    OCRLine(text="S/O Gopal Rao", confidence=0.92, page=2, bbox=BoundingBox(50, 160, 340, 188)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_weak_order.cross_document_comparison["status"] == "TOKEN_ORDER_MATCH"
    assert res_weak_order.cross_document_comparison["both_sources_independently_verified"] is False
    assert res_weak_order.cross_document_comparison["independent_validations"]["form"]["validation_status"] == "NEEDS_REVIEW"
    assert res_weak_order.cross_document_comparison["independent_validations"]["proof"]["validation_status"] == "VERIFIED"
    assert res_weak_order.validation_status == NameValidationStatus.NEEDS_REVIEW
    assert any("FORM_SOURCE_NOT_INDEPENDENTLY_VERIFIED" in e for e in res_weak_order.validation_errors)

    # 5. Form/Proof agreement when BOTH are independently verified vs disagreement -> MISMATCH
    res_agree = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [OCRLine(text="Customer Name: Mohan Rao", confidence=0.93, page=1, bbox=BoundingBox(50, 120, 380, 150))],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Government of India", confidence=0.95, page=2, bbox=BoundingBox(50, 40, 380, 70)),
                    OCRLine(text="Mohan Rao", confidence=0.94, page=2, bbox=BoundingBox(50, 120, 300, 150)),
                    OCRLine(text="S/O Krishna Rao", confidence=0.92, page=2, bbox=BoundingBox(50, 160, 340, 188)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_agree.cross_document_comparison["both_sources_independently_verified"] is True
    assert res_agree.validation_status == NameValidationStatus.VERIFIED

    res_disagree = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [OCRLine(text="Customer Name: Mohan Rao", confidence=0.93, page=1, bbox=BoundingBox(50, 120, 380, 150))],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Government of India", confidence=0.95, page=2, bbox=BoundingBox(50, 40, 380, 70)),
                    OCRLine(text="Prakash Nair", confidence=0.94, page=2, bbox=BoundingBox(50, 120, 340, 150)),
                    OCRLine(text="S/O Madhavan Nair", confidence=0.92, page=2, bbox=BoundingBox(50, 160, 360, 188)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_disagree.validation_status == NameValidationStatus.MISMATCH
    assert {c.original_value for c in res_disagree.candidates} >= {"Mohan Rao", "Prakash Nair"}


# ==============================================================================
# Phase 4: End-to-End Pipeline, UploadFile API & Multi-Entrypoint Integration Tests
# ==============================================================================

def _make_pdf_bytes_from_pages(pages_text: List[str]) -> bytes:
    import fitz
    doc = fitz.open()
    for ptxt in pages_text:
        page = doc.new_page(width=700, height=900)
        page.insert_text((50, 70), ptxt, fontsize=12)
    out = doc.tobytes()
    doc.close()
    return out


def test_phase4_api_upload_schema_conflict_missing_and_egm_non_overwrite(monkeypatch, tmp_path):
    """
    Phase 4 UploadFile-driven tests via FastAPI TestClient(app) -> POST /api/v1/documents/extract:
      1. Preserves API response schema & scalar customer_name compatibility.
      2. Populates customer_name_validation with provenance, bboxes, tokens, decoupled confidences, and reasons.
      3. Form/Proof conflict -> MISMATCH + MAP_TO_MANUAL_REVIEW + status='needs_review'.
      4. Missing customer name -> NOT_FOUND + MAP_TO_MANUAL_REVIEW + status='needs_review' (never VERIFIED).
      5. EGM applicant_name candidate reaches Step 6.7 and CANNOT silently overwrite validated customer name.
    """
    from starlette.testclient import TestClient
    from app.main import app
    from extraction.egm_models import EGMExecutionResult, EGMExtractedField, EGMRegionType

    with TestClient(app, raise_server_exceptions=False) as client:
        # Warm extractor on app.state if not yet initialized
        _probe_pdf = _make_pdf_bytes_from_pages([
            "Bharti Airtel Limited\nPostpaid Customer Relationship Form\n"
            "Customer Name: Vikram Malhotra\nFather's Name: Suresh Malhotra\n"
            "Mobile No: 9000000001\nSIM: 89910000000000000001\n"
            "House No: 12-4-56\nPin Code: 500016\n"
        ])
        warm = client.post(
            "/api/v1/documents/extract",
            files={"file": ("warm_probe.pdf", _probe_pdf, "application/pdf")},
        )
        assert warm.status_code == 200
        ext = app.state.universal_extractor

        # Spy/mock heavy HTR & EGM without altering OCR/classification/parsing
        monkeypatch.setattr(
            ext.htr_engine,
            "analyze_page_handwriting",
            lambda **kw: {"signatures": [], "handwritten_fields": {}, "handwriting_evidence": {}},
        )

        # Case A: Clean agreement + EGM injection attempt trying to overwrite with noisy/wrong string
        def _mock_egm_with_competing_name(page_images, filename, doc_id):
            return EGMExecutionResult(
                document_id=doc_id,
                filename=filename,
                status="adaptive_grounding_active",
                total_pages=len(page_images),
                extracted_fields=[
                    EGMExtractedField(
                        document_id=doc_id,
                        page_number=1,
                        field_name="applicant_name",
                        region_type=EGMRegionType.APPLICANT_NAME.value,
                        bbox={"pixel": {"x1": 60, "y1": 100, "x2": 320, "y2": 135}},
                        extracted_value="EGM DIFFERENT NAME",
                        extraction_engine="mock_egm_crop_ocr",
                        confidence=0.80,
                        localization_score=0.79,
                        ocr_confidence=0.80,
                        extraction_status="extracted",
                    )
                ],
            )

        monkeypatch.setattr(ext.egm_engine, "process_document_pages", _mock_egm_with_competing_name)

        res_egm = client.post(
            "/api/v1/documents/extract",
            files={"file": ("caf_egm_test.pdf", _probe_pdf, "application/pdf")},
        )
        assert res_egm.status_code == 200
        d_egm = res_egm.json()
        # Scalar backward compatibility preserved & EGM did NOT overwrite validated Form name
        assert d_egm["extracted_data"]["customer_name"] == "Vikram Malhotra"
        assert d_egm["extracted_data"]["subscriber_name"] == "Vikram Malhotra"
        cn_egm = d_egm["extracted_data"]["customer_name_validation"]
        assert d_egm["validation_results"]["customer_name_validation"] == cn_egm
        assert cn_egm["original_value"] == "Vikram Malhotra"
        assert cn_egm["normalized_comparison_tokens"] == ["vikram", "malhotra"]
        assert "egm" in (cn_egm["cross_document_comparison"].get("available_channels") or [])
        assert cn_egm["validation_status"] == "MISMATCH"  # EGM conflict preserved, never overwritten or auto-approved!
        assert any("PROVENANCE_CONFLICT" in e for e in cn_egm["validation_errors"])
        assert d_egm["validation_results"]["compliance_decision"] == "MAP_TO_MANUAL_REVIEW"
        assert d_egm["validation_results"]["review_required"] is True
        assert d_egm["status"] == "needs_review"

        # Case B: Form vs Proof conflict via real multi-page UploadFile PDF (EGM disabled/empty)
        monkeypatch.setattr(ext.egm_engine, "process_document_pages", lambda **kw: None)
        conflict_pdf = _make_pdf_bytes_from_pages([
            "Bharti Airtel Limited\nPostpaid Customer Relationship Form\n"
            "Customer Name: Vikram Malhotra\nFather's Name: Suresh Malhotra\n"
            "Mobile No: 9000000001\nSIM: 89910000000000000001\nPin Code: 500016\n",
            "Government of India\nUnique Identification Authority of India\n"
            "Priya Menon\nD/O Gopal Menon\nDOB: 01/05/1991\n4068 2159 9617\n",
        ])
        res_conf = client.post(
            "/api/v1/documents/extract",
            files={"file": ("caf_conflict_upload.pdf", conflict_pdf, "application/pdf")},
        )
        assert res_conf.status_code == 200
        d_conf = res_conf.json()
        cn_conf = d_conf["extracted_data"]["customer_name_validation"]
        assert cn_conf["validation_status"] == "MISMATCH"
        assert cn_conf["cross_document_comparison"]["status"] == "MATERIAL_CONFLICT"
        assert cn_conf["cross_document_comparison"]["form_candidate"] == "Vikram Malhotra"
        assert cn_conf["cross_document_comparison"]["proof_candidate"] == "Priya Menon"
        assert "CUSTOMER_NAME_MISMATCH" in (d_conf["validation_results"].get("manual_review_reasons") or [])
        assert d_conf["validation_results"]["compliance_decision"] == "MAP_TO_MANUAL_REVIEW"
        assert d_conf["validation_results"]["review_required"] is True
        assert d_conf["status"] == "needs_review"

        # Case C: Missing customer name in uploaded CAF PDF -> NOT_FOUND & MAP_TO_MANUAL_REVIEW
        missing_pdf = _make_pdf_bytes_from_pages([
            "Bharti Airtel Limited\nPostpaid Customer Relationship Form\n"
            "Father's Name: Mohit Verma\nMobile No: 9000000001\n"
            "SIM: 89910000000000000001\nPin Code: 500016\n",
        ])
        res_miss = client.post(
            "/api/v1/documents/extract",
            files={"file": ("caf_missing_name.pdf", missing_pdf, "application/pdf")},
        )
        assert res_miss.status_code == 200
        d_miss = res_miss.json()
        cn_miss = d_miss["extracted_data"]["customer_name_validation"]
        assert cn_miss["validation_status"] == "NOT_FOUND"
        assert cn_miss["validation_confidence"] == 0.0
        assert "CUSTOMER_NAME_NOT_FOUND" in (d_miss["validation_results"].get("manual_review_reasons") or [])
        assert d_miss["validation_results"]["compliance_decision"] == "MAP_TO_MANUAL_REVIEW"
        assert d_miss["validation_results"]["review_required"] is True
        assert d_miss["status"] == "needs_review"


def test_phase4_consistent_entrypoints_and_real_pdf_upload(monkeypatch, tmp_path):
    """
    Verifies consistent customer-name extraction & validation across:
      1. POST /api/v1/documents/extract (app.main:app)
      2. POST /api/v1/extract-caf (enterprise_kyc_extractor.api:app)
      3. POST /api/v1/process-caf-pipeline (enterprise_kyc_extractor.api:app)
      4. scripts.process_15_reserve_caf_pdfs.process_15_pdf (batch)
      5. enterprise_kyc_extractor.cli.main (CLI)
    plus live UploadFile verification on real PDF 'SYNTH_CAF_DOC.pdf' if present.
    """
    import json as _json
    import sys as _sys
    from starlette.testclient import TestClient
    from app.main import app as main_app
    from enterprise_kyc_extractor.api import app as kyc_app
    from enterprise_kyc_extractor import cli as kyc_cli
    from preprocessing.stamp_detector import StampDetector
    from scripts.process_15_reserve_caf_pdfs import process_15_pdf

    shared_pdf_bytes = _make_pdf_bytes_from_pages([
        "Bharti Airtel Limited\nPostpaid Customer Relationship Form\n"
        "Customer Name: Ananya Sen-Das\n"
        "Father's Name: Subir Sen\n"
        "Mobile No: 9000000002\nSIM: 89910000000000000002\n"
        "House No: 22-B\nPin Code: 500016\n",
        "Government of India\nUnique Identification Authority of India\n"
        "Ananya Sen-Das\n"
        "D/O Subir Sen\n"
        "DOB: 14/03/1993\n"
        "9000 0000 0001\n",
    ])
    pdf_disk = tmp_path / "shared_caf_consistency.pdf"
    pdf_disk.write_bytes(shared_pdf_bytes)

    with TestClient(main_app, raise_server_exceptions=False) as c_main:
        r_univ = c_main.post(
            "/api/v1/documents/extract",
            files={"file": ("shared_caf_consistency.pdf", shared_pdf_bytes, "application/pdf")},
        )
    assert r_univ.status_code == 200
    d_univ = r_univ.json()

    with TestClient(kyc_app, raise_server_exceptions=False) as c_kyc:
        r_caf = c_kyc.post(
            "/api/v1/extract-caf",
            files={"file": ("shared_caf_consistency.pdf", shared_pdf_bytes, "application/pdf")},
        )
        r_pipe = c_kyc.post(
            "/api/v1/process-caf-pipeline",
            files={"file": ("shared_caf_consistency.pdf", shared_pdf_bytes, "application/pdf")},
        )
    assert r_caf.status_code == 200
    assert r_pipe.status_code == 200
    d_caf = r_caf.json()
    d_pipe = r_pipe.json()

    d_batch = process_15_pdf(str(pdf_disk), RapidOCREngine(), StampDetector(), {}, index=1, total=1)

    # CLI entrypoint on rendered page 1 image
    import fitz
    doc_r = fitz.open(str(pdf_disk))
    pix = doc_r[0].get_pixmap(dpi=180)
    cli_img = tmp_path / "shared_caf_page1.png"
    pix.save(str(cli_img))
    doc_r.close()
    cli_out = tmp_path / "cli_out.json"
    monkeypatch.setattr(
        _sys,
        "argv",
        ["cli.py", "--image", str(cli_img), "--output", str(cli_out), "--evidence-dir", str(tmp_path / "cli_ev")],
    )
    kyc_cli.main()
    d_cli = _json.loads(cli_out.read_text(encoding="utf-8"))

    # All 5 entrypoints preserve the exact hyphenated customer name with zero component fabrication
    assert d_univ["extracted_data"]["customer_name"] == "Ananya Sen-Das"
    assert d_caf["subscriber"]["full_name"] == "Ananya Sen-Das"
    assert d_caf["subscriber"]["first_name"] is None
    assert d_pipe["subscriber_details"]["customer_name"] == "Ananya Sen-Das"
    assert d_batch["subscriber_details"]["customer_name"] == "Ananya Sen-Das"
    assert d_cli["subscriber"]["full_name"] == "Ananya Sen-Das"
    assert d_univ["extracted_data"]["customer_name_validation"]["validation_status"] == "VERIFIED"
    assert d_pipe["customer_name_validation"]["validation_status"] == "VERIFIED"
    assert d_batch["customer_name_validation"]["validation_status"] == "VERIFIED"

    # Real PDF upload test via POST /api/v1/documents/extract if present on disk
    real_pdf = Path("tests/fixtures/synthetic_caf_01.pdf")
    if real_pdf.exists():
        with TestClient(main_app, raise_server_exceptions=False) as c_real:
            r_real = c_real.post(
                "/api/v1/documents/extract",
                files={"file": (real_pdf.name, real_pdf.read_bytes(), "application/pdf")},
            )
        assert r_real.status_code == 200
        d_real = r_real.json()
        cn_real = d_real["extracted_data"]["customer_name_validation"]
        assert d_real["document_type"] == "airtel_caf"
        assert d_real["extracted_data"]["customer_name"] == cn_real["original_value"]
        assert cn_real["original_value"] == "Venkatesh Rao Malladi"
        assert cn_real["cross_document_comparison"]["proof_candidate"] == "Malladi Venkatesh Rao"
        assert cn_real["cross_document_comparison"]["status"] == "TOKEN_ORDER_MATCH"
        assert cn_real["validation_status"] == "VERIFIED"
        assert cn_real["source"]["bounding_box"] is not None
        assert "rejected_candidates" in cn_real
        assert "manual_review_reasons" in cn_real


def test_phase4_validation_confidence_strictly_bounded_by_min_and_single_page_non_kyc_status(monkeypatch):
    """
    Focused regression test for Phase 4 review findings:
      1. validation_confidence strictly equals round(min(ocr_confidence, association_confidence), 4)
         on VERIFIED corroborated packets (never inflated by arithmetic averaging).
      2. Single-page non-KYC documents (invoice, bank_statement) are not forced to 'needs_review'
         by CrossPageReconciliationEngine's statutory proof-attachment check, while genuinely
         defective single-page airtel_caf inputs still trigger MAP_TO_MANUAL_REVIEW + 'needs_review'.
    """
    engine = UniversalCustomerNameEngine()
    res = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    OCRLine(text="Customer's Name", confidence=0.95, page=1, bbox=BoundingBox(238, 1262, 555, 1322)),
                    OCRLine(text="Venkatesh Rao Malladi", confidence=0.9364, page=1, bbox=BoundingBox(932, 1257, 1522, 1319)),
                ],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Government of India", confidence=0.95, page=2, bbox=BoundingBox(50, 40, 380, 70)),
                    OCRLine(text="Malladi Venkatesh Rao", confidence=0.8605, page=2, bbox=BoundingBox(50, 120, 460, 150)),
                    OCRLine(text="S/O Late Malladi Narayana", confidence=0.91, page=2, bbox=BoundingBox(50, 160, 470, 188)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
        parser_candidates=[
            {
                "value": "Venkatesh Rao Malladi",
                "page_number": 1,
                "bounding_box": {"x1": 932.0, "y1": 1257.0, "x2": 1522.0, "y2": 1319.0},
                "ocr_confidence": 0.9364,
                "association_confidence": 0.94,
                "field_label": "Customer's Name",
                "source_role": "primary_form",
                "document_source": "form",
                "extraction_method": "caf_form_parser",
            },
            {
                "value": "Malladi Venkatesh Rao",
                "page_number": 2,
                "bounding_box": {"x1": 1902.0, "y1": 3877.0, "x2": 2514.0, "y2": 3952.0},
                "ocr_confidence": 0.8605,
                "association_confidence": 0.88,
                "field_label": "proof_header_following_line",
                "source_role": "identity_proof",
                "document_source": "proof",
                "extraction_method": "caf_proof_parser",
            },
        ],
    )
    assert res.validation_status == NameValidationStatus.VERIFIED
    assert res.ocr_confidence == 0.9364
    assert res.association_confidence == 0.94
    assert res.validation_confidence == 0.9364
    assert res.validation_confidence <= min(res.ocr_confidence, res.association_confidence)

    # Single-page bank statement with missing proof attachment from EGM must stay completed;
    # Single-page airtel_caf missing required KYC fields must stay needs_review.
    from extraction.egm_models import EGMExecutionResult
    ext = UniversalDocumentExtractor()
    monkeypatch.setattr(ext.htr_engine, "analyze_page_handwriting", lambda **kw: {"signatures": [], "handwritten_fields": {}, "handwriting_evidence": {}})
    monkeypatch.setattr(
        ext.egm_engine,
        "process_document_pages",
        lambda page_images, filename, doc_id: EGMExecutionResult(
            document_id=doc_id,
            filename=filename,
            status="adaptive_grounding_active",
            total_pages=len(page_images),
            cross_page_reconciliation={
                "reconciliation_decision": "MANUAL_REVIEW_REQUIRED",
                "defects_detected": ["[MISSING_ATTACHMENT] Statutory identity proof card is not attached to this application."],
            },
        ),
    )

    bank_pdf = _make_pdf_bytes_from_pages([
        "STATE BANK OF INDIA\nACCOUNT STATEMENT\nAccount Number: 900000000002\n"
        "IFSC: SBIN0001234\nCustomer Name: SNEHA KULKARNI\n"
        "Statement Period: 01/10/2026 to 31/10/2026\n"
        "Opening Balance: Rs. 125400.00\nClosing Balance: Rs. 168950.00\n"
    ])
    bank_res = ext.process(bank_pdf, filename="sbi_statement.pdf")
    assert bank_res["document_type"] == "bank_statement"
    assert bank_res["status"] in ("completed", "partially_completed")
    assert bank_res["extracted_data"]["customer_name_validation"]["validation_status"] == "VERIFIED"

    caf_single_pdf = _make_pdf_bytes_from_pages([
        "Bharti Airtel Limited\nPostpaid Customer Relationship Form\n"
        "Mobile No: 9000000001\nSIM: 89910000000000000001\n"
    ])
    caf_res = ext.process(caf_single_pdf, filename="incomplete_caf.pdf")
    assert caf_res["document_type"] == "airtel_caf"
    assert caf_res["status"] == "needs_review"
    assert caf_res["validation_results"]["compliance_decision"] == "MAP_TO_MANUAL_REVIEW"


# ==============================================================================
# Blind Hold-Out & Dataset Evaluation Verification (Phase 4)
# ==============================================================================

def test_blind_benchmark_all_splits_accuracy_and_zero_false_verifications():
    metrics = compute_name_benchmark_metrics(FIXTURE_PATH)
    overall = metrics["overall"]
    by_split = metrics["by_split"]

    # Print formatted metrics table for audit capture
    print("\n=== UNIVERSAL NAME BENCHMARK METRICS ===")
    print(json.dumps(metrics, indent=2))

    # Strict quality gates across overall + blind hold-outs
    assert overall["false_verification_rate"] == 0.0
    assert overall["exact_name_match_accuracy"] >= 0.90
    assert overall["cer"] <= 0.05
    assert overall["wer"] <= 0.05
    assert overall["cross_doc_conflict_detection_accuracy"] == 1.0

    for split_name in ("development", "regression", "unseen_name_holdout", "unseen_template_holdout"):
        sp = by_split[split_name]
        assert sp["total_samples"] >= 4
        assert sp["false_verification_rate"] == 0.0, f"False verification in {split_name}"
        assert sp["exact_name_match_accuracy"] >= 0.85, f"Low exact match in {split_name}: {sp}"


def test_phase4_rejects_poi_pointers_merged_labels_and_uncorroborated_multipage_caf():
    """
    Phase 4 Critical Defect #1 safeguards:
      1. Rejects OCR-merged POI pointers ('Asgiven inPOlattached') and preserves rejected provenance.
      2. Rejects camelCase/merged template placeholders ('FirstName', 'AIRTELMONEY'), form headings
         ('and Address of Applicant'), OCR-garbled 'Govemment of Ihidia', and isolated 1-char 'B'.
      3. Rejects OCR-garbled non-customer labels ('Eisting Operstor Name', 'Fntheri lushand name')
         and Local Reference bare 'Name' contexts.
      4. Never auto-VERIFIES an uncorroborated single-side candidate in a multi-page airtel_caf
         packet merely on high OCR confidence, and reproduces the 1160 layout safely.
    """
    noise_variants = (
        "Asgiven inPOlattached",
        "As given in POI attached",
        "as per attached POA",
        "FirstName",
        "MiddleName",
        "LastName",
        "and Address of Applicant",
        "Amount of Transaction",
        "AIRTELMONEY",
        "Govemment of Ihidia",
        "B",
    )
    for bad in noise_variants:
        cleaned, notes = preserve_and_clean_name(bad)
        assert cleaned is None, f"Expected rejection for {bad!r}, got {cleaned!r}"
        assert notes

    engine = UniversalCustomerNameEngine()

    # 1. Form page with Customer's Name -> Asgiven inPOlattached + Local Reference Name' -> B
    res_ptr_only = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "width": 1000.0,
                "height": 1400.0,
                "lines": [
                    OCRLine(text="Customer s Name", confidence=0.84, page=1, bbox=BoundingBox(50, 200, 240, 225)),
                    OCRLine(text="Asgiven inPOlattached", confidence=0.82, page=1, bbox=BoundingBox(50, 228, 255, 252)),
                    OCRLine(text="LOCAL REFERENCE", confidence=0.86, page=1, bbox=BoundingBox(50, 620, 260, 645)),
                    OCRLine(text="Name'", confidence=0.72, page=1, bbox=BoundingBox(50, 650, 120, 672)),
                    OCRLine(text="B", confidence=0.09, page=1, bbox=BoundingBox(50, 680, 70, 700)),
                    OCRLine(text="MNP PORT-IN DETAILS", confidence=0.82, page=1, bbox=BoundingBox(400, 620, 620, 645)),
                    OCRLine(text="Eisting Operstor Name", confidence=0.74, page=1, bbox=BoundingBox(400, 650, 620, 675)),
                    OCRLine(text="AIRTELMONEY", confidence=0.88, page=1, bbox=BoundingBox(410, 685, 590, 710)),
                ],
                "low_confidence_lines": [],
            }
        ],
        doc_type="airtel_caf",
        parser_candidates=[
            {
                "value": "Asgiven inPOlattached",
                "page_number": 1,
                "bounding_box": {"x1": 50.0, "y1": 228.0, "x2": 255.0, "y2": 252.0},
                "ocr_confidence": 0.8184,
                "association_confidence": 0.94,
                "field_label": "Customer's Name",
                "source_role": "primary_form",
                "document_source": "form",
                "extraction_method": "caf_form_parser",
                "ocr_text": "Asgiven inPOlattached",
            }
        ],
    )
    assert res_ptr_only.validation_status == NameValidationStatus.NOT_FOUND
    assert res_ptr_only.original_value is None
    rej_texts = {c.original_value for c in res_ptr_only.rejected_candidates}
    assert "Asgiven inPOlattached" in rej_texts
    ptr_rej = next(c for c in res_ptr_only.rejected_candidates if c.original_value == "Asgiven inPOlattached")
    assert ptr_rej.source.page_number == 1
    assert ptr_rej.source.bounding_box is not None
    assert "contractual_poi_pointer" in ptr_rej.rejection_reasons

    # 2. FirstName placeholder & OCR-garbled relative label must reject both
    res_tpl_rel = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "lines": [
                    OCRLine(text="Customer's Name:", confidence=0.85, page=1, bbox=BoundingBox(50, 200, 240, 225)),
                    OCRLine(text="FirstName", confidence=0.89, page=1, bbox=BoundingBox(300, 228, 420, 250)),
                ],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "lines": [
                    OCRLine(text="Fntheri lushand name : Dubhaiah", confidence=0.84, page=2, bbox=BoundingBox(100, 300, 480, 330)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_tpl_rel.validation_status == NameValidationStatus.NOT_FOUND
    assert res_tpl_rel.original_value is None

    # 3. 1160 layout reproduction: Form has pointer only (no valid Form name), Proof Page 2 has Aadhaar holder
    # Must extract real Aadhaar holder instead of Asgiven inPOlattached, and must NEVER return VERIFIED without Form corroboration
    res_1160_sim = engine.extract_and_validate(
        page_records=[
            {
                "page_number": 1,
                "width": 1000.0,
                "height": 1400.0,
                "lines": [
                    OCRLine(text="Customer s Name", confidence=0.84, page=1, bbox=BoundingBox(50, 200, 240, 225)),
                    OCRLine(text="Asgiven inPOlattached", confidence=0.82, page=1, bbox=BoundingBox(50, 228, 255, 252)),
                ],
                "low_confidence_lines": [],
            },
            {
                "page_number": 2,
                "width": 1000.0,
                "height": 1400.0,
                "lines": [
                    OCRLine(text="Govermment of Inidia", confidence=0.77, page=2, bbox=BoundingBox(100, 120, 450, 150)),
                    OCRLine(text="saooas/EnrollmentNo.:2020/10797/01492", confidence=0.83, page=2, bbox=BoundingBox(100, 170, 500, 200)),
                    OCRLine(text="To", confidence=0.62, page=2, bbox=BoundingBox(100, 220, 140, 245)),
                    OCRLine(text="RAAVADA KRISHNANURTI", confidence=0.89, page=2, bbox=BoundingBox(100, 480, 420, 510)),
                    OCRLine(text="Father:raavada venkatesh", confidence=0.89, page=2, bbox=BoundingBox(100, 520, 500, 550)),
                ],
                "low_confidence_lines": [],
            },
        ],
        doc_type="airtel_caf",
    )
    assert res_1160_sim.original_value == "RAAVADA KRISHNANURTI"
    assert res_1160_sim.validation_status == NameValidationStatus.NEEDS_REVIEW
    assert "CROSS_DOC_UNCORROBORATED_MULTI_PAGE" in res_1160_sim.validation_errors
    assert any(c.original_value == "Asgiven inPOlattached" for c in res_1160_sim.rejected_candidates)
