"""
DocuForge Telecom KYC Appliance - Production Accuracy Evaluation
Evaluates extracted fields against ground-truth telecom KYC records and saves results.
"""

import json
from pathlib import Path
from enterprise_kyc_extractor.parser import AirtelCAFParser
from enterprise_kyc_extractor.evaluation.metrics import character_error_rate, field_match_score

GROUND_TRUTH = {
    "serial_barcode": "APG5152347",
    "aadhaar_number": "430561792352",
    "allocated_mobile_number": "9676000948",
    "sim_iccid": "89914909900006534350",
    "customer_name": "KANAKA PRASAD VADDADI",
    "father_name": "VADDADI ESWARA RAO",
    "dob": "01/01/1982",
    "gender": "Male",
    "pin_code": "530001",
    "state": "Andhra Pradesh",
    "city": "Visakhapatnam"
}

def evaluate():
    base_dir = Path(__file__).resolve().parent.parent
    sample_img = base_dir / "data" / "samples" / "airtel_caf_sample.jpg"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("==========================================================================")
    print("      DocuForge Enterprise Telecom KYC - Accuracy & Precision Audit       ")
    print("==========================================================================")
    print(f"Sample under audit: {sample_img.name}\n")

    parser = AirtelCAFParser(evidence_dir=base_dir / "output" / "evidence")
    record = parser.parse(sample_img, confidence_threshold=0.85)

    extracted = {
        "serial_barcode": record.identifiers.serial_barcode,
        "aadhaar_number": record.identifiers.aadhaar_number,
        "allocated_mobile_number": record.identifiers.allocated_mobile_number,
        "sim_iccid": record.identifiers.sim_iccid,
        "customer_name": record.subscriber.full_name,
        "father_name": record.subscriber.father_or_husband_name,
        "dob": record.subscriber.dob,
        "gender": record.subscriber.gender,
        "pin_code": record.address.pin_code,
        "state": record.address.state,
        "city": record.address.city_or_district
    }

    eval_matrix = []
    total_acc = 0.0

    print(f"{'Field Name':<25} | {'Ground Truth':<22} | {'Extracted Value':<22} | {'Match %':<8} | {'CER':<6}")
    print("-" * 92)

    for field, gt_val in GROUND_TRUTH.items():
        ext_val = extracted.get(field, "")
        cer = character_error_rate(gt_val, ext_val)
        acc = field_match_score(gt_val, ext_val) * 100.0
        total_acc += acc
        eval_matrix.append({
            "field": field,
            "ground_truth": gt_val,
            "extracted": ext_val,
            "accuracy_percent": round(acc, 2),
            "character_error_rate": round(cer, 4)
        })
        print(f"{field:<25} | {gt_val:<22} | {ext_val:<22} | {acc:>6.1f}%  | {cer:>5.3f}")

    mean_acc = total_acc / len(GROUND_TRUTH)
    print("-" * 92)
    print(f"Mean Field-Level Accuracy: {mean_acc:.2f}%\n")

    audit_summary = {
        "sample": sample_img.name,
        "overall_accuracy_percent": round(mean_acc, 2),
        "total_fields_evaluated": len(GROUND_TRUTH),
        "decision": record.decision,
        "verhoeff_passed": record.audit.aadhaar_checksum_valid,
        "sim_iccid_passed": record.audit.sim_iccid_valid,
        "name_signature_score": record.nlp_intelligence.name_signature_consistency_score,
        "detailed_metrics": eval_matrix
    }

    output_path = results_dir / "accuracy_matrix.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print(f"Evaluation report successfully written to: {output_path}")
    print("==========================================================================\n")
    return audit_summary

if __name__ == "__main__":
    evaluate()

