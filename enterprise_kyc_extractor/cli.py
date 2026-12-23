"""
DocuForge Enterprise Telecom KYC - Standalone CLI Subsystem
Command-line tool to process, verify, and route telecom KYC forms with HITL queue reporting.
"""

import argparse
import sys
from pathlib import Path

from enterprise_kyc_extractor.parser import AirtelCAFParser
from enterprise_kyc_extractor.models import DecisionStatus


def main():
    parser = argparse.ArgumentParser(
        description="DocuForge Standalone Telecom KYC Extraction & Review Tool",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--image", "-i", type=str, required=True, help="Path to scanned CAF image (JPG/PNG/TIFF)")
    parser.add_argument("--output", "-o", type=str, default="caf_extraction_result.json", help="Path to output JSON")
    parser.add_argument("--evidence-dir", "-e", type=str, default="evidence_output", help="Directory to save visual evidence crops")
    parser.add_argument("--threshold", "-t", type=float, default=0.85, help="Confidence threshold below which items map to Manual Review")

    args = parser.parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"❌ Error: Image not found at {image_path}")
        sys.exit(1)

    print(f"🔍 Parsing Telecom CAF: {image_path.name} (Threshold: {args.threshold:.0%})...")
    evidence_path = Path(args.evidence_dir)
    caf_parser = AirtelCAFParser(evidence_dir=evidence_path, default_threshold=args.threshold)

    try:
        record = caf_parser.parse(image_path, confidence_threshold=args.threshold)
    except Exception as ex:
        print(f"❌ Extraction failed: {ex}")
        sys.exit(1)

    # Save Output JSON
    out_file = Path(args.output)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(record.model_dump_json(indent=2))

    # Terminal Dashboard
    status_emoji = "✅" if record.decision == DecisionStatus.AUTO_APPROVED else "⚠️"
    print("\n" + "=" * 70)
    print(f"📋 AIRTEL PREPAID CAF EXTRACTION RESULT {status_emoji}")
    print("=" * 70)
    print(f"• System Decision:    {record.decision.value}")
    print(f"• Overall Confidence: {record.overall_confidence:.1%} (Threshold: {record.threshold_used:.1%})")
    print(f"• Subscriber Name:    {record.subscriber.full_name}")
    print(f"• Father's Name:      {record.subscriber.father_or_husband_name}")
    print(f"• Allocated Mobile:   {record.identifiers.allocated_mobile_number}")
    print(f"• SIM ICCID:          {record.identifiers.sim_iccid}")
    print(f"• Aadhaar Number:     {record.identifiers.aadhaar_number}")
    print(f"• City & State:       {record.address.city_or_district}, {record.address.state} - {record.address.pin_code}")
    print(f"• POI / POA Type:     {record.poi_poa.photo_id_type} ({record.poi_poa.photo_id_number})")
    print(f"• Processing Latency: {record.processing_time_ms} ms")

    # NLP Intelligence
    nlp = record.nlp_intelligence
    print("-" * 70)
    print("🧠 ADVANCED NLP INTELLIGENCE REPORT")
    print("-" * 70)
    print(f"• Name <-> Signature NLP Match: {nlp.name_signature_consistency_score:.1%} ({nlp.name_signature_match_verdict})")
    print(f"• Phonetic Canonical City:      {nlp.phonetic_location_canonical}")
    print(f"• Detected Document Scripts:    {', '.join(nlp.detected_scripts)}")
    print(f"• Address Decomposed (NLP):     Door: {nlp.address_parsed_components['door_number']}, Street: {nlp.address_parsed_components['street_name']}, Landmark: {nlp.address_parsed_components['locality_or_landmark']}")

    # Manual Review Queue Section
    if record.manual_review_queue.requires_human_review:
        print("\n" + "!" * 70)
        print(f"🚨 HUMAN-IN-THE-LOOP (HITL) MANUAL REVIEW QUEUE")
        print(f"• Escalation Level: {record.manual_review_queue.escalation_level}")
        print(f"• Total Flagged:    {record.manual_review_queue.total_flagged_fields} item(s)")
        print(f"• Instructions:     {record.manual_review_queue.reviewer_instructions}")
        print("!" * 70)
        for item in record.manual_review_queue.items_to_review:
            print(f"  👉 Field: '{item.field_name}' | Value: '{item.extracted_value}' | Conf: {item.confidence:.2f}")
            print(f"     Reason: {item.reason}")
            if item.suggested_correction:
                print(f"     Suggested: {item.suggested_correction}")
            if item.crop_image_path:
                print(f"     Crop Canvas: {item.crop_image_path}")

    print("=" * 70)
    print(f"💾 Structured Output JSON: {out_file.resolve()}")
    print(f"📸 Visual Evidence Assets: {evidence_path.resolve()}/")


if __name__ == "__main__":
    main()
