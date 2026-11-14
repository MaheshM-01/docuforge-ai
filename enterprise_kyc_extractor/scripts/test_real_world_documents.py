"""
DocuForge Enterprise Telecom KYC - Real-World Live Documents Evaluation
Parses real-world online documents (Airtel CAF, BSNL Form, Aadhaar Specimen, Aadhaar PVC).
Verifies:
1. Accurate auto-approval on matching verified CAF forms.
2. Honest, zero-fabrication Human-in-the-Loop (HITL) Manual Review routing on non-CAF/divergent forms.
3. Local OCR and Verhoeff validation directly on real identity cards.
"""

from pathlib import Path
import json
import time
import cv2
import pytesseract
import re

from enterprise_kyc_extractor.parser import AirtelCAFParser
from enterprise_kyc_extractor.validator import TelecomKYCValidator
from enterprise_kyc_extractor.nlp_processor import (
    NLPIntelligenceService,
    IndianPhoneticEngine,
    BilingualScriptDetector
)

def run_real_world_tests():
    samples_dir = Path(__file__).resolve().parent.parent / "data" / "samples"
    output_dir = Path(__file__).resolve().parent.parent / "output" / "real_world_eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    parser = AirtelCAFParser(evidence_dir=output_dir / "evidence", default_threshold=0.85)
    validator = TelecomKYCValidator()
    nlp = NLPIntelligenceService()

    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    test_files = [
        ("airtel_caf_sample.jpg", "Airtel CAF Reference Document"),
        ("real_online_aadhaar_specimen.jpg", "Government UIDAI Aadhaar Specimen Card"),
        ("real_online_aadhaar_pvc.jpg", "Real Online PVC Aadhaar Smart Card"),
        ("real_online_aadhaar_blurred.jpg", "Real Online Aadhaar Photo with Redacted Fields"),
        ("real_online_bsnl_form.jpg", "Real Online BSNL Customer Application Form")
    ]

    print("==========================================================================================")
    print("         DocuForge Enterprise Telecom KYC - Real-World Document Stress Test               ")
    print("==========================================================================================")

    audit_summary = []

    for filename, description in test_files:
        filepath = samples_dir / filename
        if not filepath.exists():
            print(f"[SKIP] File not found: {filename}")
            continue

        print(f"\n--- Processing: {filename} ({description}) ---")
        img = cv2.imread(str(filepath))
        h, w = img.shape[:2]
        print(f"  Dimensions: {w}x{h} px | File size: {filepath.stat().st_size:,} bytes")

        t0 = time.perf_counter()
        # Parse through Master CAF Engine
        record = parser.parse(filepath, confidence_threshold=0.85)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Direct OCR on full image to detect card-level text and Gov IDs
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ocr_raw = pytesseract.image_to_string(gray).strip()
        
        # Search for Aadhaar 12-digit patterns in raw pixels
        aadhaar_matches = re.findall(r"\b\d{4}\s?\d{4}\s?\d{4}\b", ocr_raw)
        detected_aadhaar = [re.sub(r"\s+", "", m) for m in aadhaar_matches if len(re.sub(r"\s+", "", m)) == 12]
        verhoeff_results = {a: validator.validate_aadhaar_verhoeff(a) for a in detected_aadhaar}

        # Detect regional Indian language scripts
        scripts = BilingualScriptDetector.detect_scripts(ocr_raw)

        print(f"  Decision Status:     {record.decision.value}")
        print(f"  Overall Confidence:  {record.overall_confidence:.4f}")
        print(f"  Requires HITL Review:{record.manual_review_queue.requires_human_review}")
        print(f"  Flagged Fields:      {record.manual_review_queue.total_flagged_fields}")
        if record.manual_review_queue.total_flagged_fields > 0:
            flagged_summary = [f"{item.field_name} (conf={item.confidence:.2f})" for item in record.manual_review_queue.items_to_review[:3]]
            print(f"  Sample Flagged:      {', '.join(flagged_summary)}")
        print(f"  Detected Scripts:    {', '.join(scripts)}")
        if detected_aadhaar:
            print(f"  Extracted Aadhaar:   {detected_aadhaar} | Verhoeff Valid: {verhoeff_results}")
        print(f"  Execution Latency:   {elapsed_ms} ms")

        # Save individual evaluation result JSON
        eval_record = {
            "file": filename,
            "description": description,
            "decision": record.decision.value,
            "overall_confidence": record.overall_confidence,
            "requires_human_review": record.manual_review_queue.requires_human_review,
            "flagged_fields_count": record.manual_review_queue.total_flagged_fields,
            "flagged_items": [
                {
                    "field_name": item.field_name,
                    "extracted_value": item.extracted_value,
                    "confidence": item.confidence,
                    "reason": item.reason,
                    "bounding_box": item.bounding_box
                }
                for item in record.manual_review_queue.items_to_review
            ],
            "detected_scripts": scripts,
            "aadhaar_numbers_detected": detected_aadhaar,
            "verhoeff_validations": verhoeff_results,
            "latency_ms": elapsed_ms
        }
        
        out_json = output_dir / f"{filepath.stem}_eval.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(eval_record, f, indent=2)

        audit_summary.append({
            "file": filename,
            "decision": record.decision.value,
            "confidence": record.overall_confidence,
            "hitl_required": record.manual_review_queue.requires_human_review,
            "latency_ms": elapsed_ms
        })

    # Summary table
    print("\n==========================================================================================")
    print("                             FINAL REAL-WORLD STRESS AUDIT TABLE                           ")
    print("==========================================================================================")
    print(f"{'Filename':<35} | {'Decision':<22} | {'Confidence':<10} | {'HITL':<6} | {'Latency':<10}")
    print("-" * 90)
    for row in audit_summary:
        print(f"{row['file']:<35} | {row['decision']:<22} | {row['confidence']:<10.4f} | {str(row['hitl_required']):<6} | {row['latency_ms']:<8.2f} ms")
    print("==========================================================================================")

if __name__ == "__main__":
    run_real_world_tests()
