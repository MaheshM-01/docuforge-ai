"""
DocuForge Enterprise Telecom KYC - Standalone CLI Subsystem
Command-line tool to process, verify, and export telecom KYC forms.
"""

import argparse
import json
import sys
from pathlib import Path

from enterprise_kyc_extractor.parser import AirtelCAFParser


def main():
    parser = argparse.ArgumentParser(
        description="DocuForge Standalone Telecom KYC Extraction Tool",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--image", "-i", type=str, required=True, help="Path to scanned CAF image (JPG/PNG/TIFF)")
    parser.add_argument("--output", "-o", type=str, default="caf_extraction_result.json", help="Path to output JSON")
    parser.add_argument("--evidence-dir", "-e", type=str, default="evidence_output", help="Directory to save visual evidence crops")

    args = parser.parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"❌ Error: Image not found at {image_path}")
        sys.exit(1)

    print(f"🔍 Parsing Telecom CAF: {image_path.name}...")
    evidence_path = Path(args.evidence_dir)
    caf_parser = AirtelCAFParser(evidence_dir=evidence_path)

    try:
        record = caf_parser.parse(image_path)
    except Exception as ex:
        print(f"❌ Extraction failed: {ex}")
        sys.exit(1)

    # Save Output JSON
    out_file = Path(args.output)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(record.model_dump_json(indent=2))

    print("\n" + "=" * 65)
    print("📋 AIRTEL PREPAID CAF EXTRACTION RESULT")
    print("=" * 65)
    print(f"• Subscriber Name:  {record.subscriber.full_name}")
    print(f"• Father's Name:    {record.subscriber.father_or_husband_name}")
    print(f"• Allocated Mobile: {record.identifiers.allocated_mobile_number}")
    print(f"• SIM ICCID:        {record.identifiers.sim_iccid}")
    print(f"• Aadhaar Number:   {record.identifiers.aadhaar_number}")
    print(f"• City & State:     {record.address.city_or_district}, {record.address.state} - {record.address.pin_code}")
    print(f"• POI / POA Type:   {record.poi_poa.photo_id_type} ({record.poi_poa.photo_id_number})")
    print(f"• KYC Decision:     {record.audit.overall_kyc_status.value} (Confidence: {record.audit.confidence_score:.1%})")
    print(f"• Processing Time:  {record.processing_time_ms} ms")
    print("=" * 65)
    print(f"💾 JSON Saved: {out_file.resolve()}")
    print(f"📸 Visual Evidence Saved: {evidence_path.resolve()}/")


if __name__ == "__main__":
    main()
