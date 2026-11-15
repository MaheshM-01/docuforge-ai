import json
import os
import sys
from pathlib import Path

# Add project root and parent to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR.parent))

# Set tesseract path for windows host if installed
import pytesseract
if os.path.exists(r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

from enterprise_kyc_extractor.parser import AirtelCAFParser
from enterprise_kyc_extractor.dossier.pipeline import TelecomDossierPipeline

def evaluate_samples():
    sample1_path = BASE_DIR / "data" / "samples" / "airtel_caf_sample.jpg"
    sample2_path = BASE_DIR / "data" / "samples" / "1316_8897583778.pdf"
    
    output_dir = BASE_DIR / "output" / "evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("EVALUATING SAMPLE 1: Single-Page Airtel CAF (airtel_caf_sample.jpg)")
    print("=" * 80)
    parser = AirtelCAFParser(evidence_dir=BASE_DIR / "evidence_output")
    record1 = parser.parse(sample1_path)
    json1_path = output_dir / "sample1_airtel_caf_output.json"
    with open(json1_path, "w", encoding="utf-8") as f:
        json.dump(record1.model_dump(), f, indent=2, ensure_ascii=False)
    print(f"Sample 1 parsed successfully in {record1.processing_time_ms} ms.")
    print(f"  Name: {record1.subscriber.full_name}")
    print(f"  Father name: {record1.subscriber.father_or_husband_name}")
    print(f"  Dob / Age: DOB={record1.subscriber.dob}, Age={record1.subscriber.age}")
    print(f"  Local address: {record1.address.house_or_flat}, {record1.address.street_or_village}, {record1.address.locality_or_tehsil}, {record1.address.city_or_district}, {record1.address.state} - {record1.address.pin_code}")
    if record1.permanent_address:
        print(f"  Permanent address: {record1.permanent_address.house_or_flat}, {record1.permanent_address.street_or_village}, {record1.permanent_address.locality_or_tehsil}, {record1.permanent_address.city_or_district}, {record1.permanent_address.state} - {record1.permanent_address.pin_code}")
    print(f"  POI type: {record1.poi_poa.photo_id_type} (Doc No: {record1.poi_poa.photo_id_number})")
    print(f"  POA type: {record1.poi_poa.address_proof_type} (Doc No: {record1.poi_poa.address_proof_number})")
    if record1.pos_retailer:
        print(f"  POS / Retailer name: {record1.pos_retailer.retailer_name}")
        print(f"  POS / Retailer number: {record1.pos_retailer.retailer_number}")
        print(f"  POS / Retailer address: {record1.pos_retailer.retailer_address} (Pin: {record1.pos_retailer.retailer_pincode})")
    if record1.ev_officer:
        print(f"  EV officer details: Name={record1.ev_officer.officer_name}, Designation={record1.ev_officer.designation}, EmpID={record1.ev_officer.employee_id}, Date={record1.ev_officer.activation_date}")
    print(f"  Subscriber Category: {record1.identifiers.subscriber_status}")
    print(f"  Decision: {record1.decision}")
    print(f"Saved JSON to: {json1_path}")
    
    print("\n" + "=" * 80)
    print("EVALUATING SAMPLE 2: Multi-Page Telecom Dossier (1316_8897583778.pdf)")
    print("=" * 80)
    pipeline = TelecomDossierPipeline(evidence_dir=BASE_DIR / "evidence_output")
    dossier_record = pipeline.process_dossier(sample2_path)
    json2_path = output_dir / "sample2_dossier_1316_output.json"
    with open(json2_path, "w", encoding="utf-8") as f:
        json.dump(dossier_record.model_dump(), f, indent=2, ensure_ascii=False)
    caf = dossier_record.caf_record
    print(f"Sample 2 parsed successfully in {dossier_record.processing_time_ms} ms across {dossier_record.total_pages} pages.")
    print(f"  Name: {caf.subscriber.full_name}")
    print(f"  Father name: {caf.subscriber.father_or_husband_name}")
    print(f"  Dob / Age: DOB={caf.subscriber.dob}, Age={caf.subscriber.age}")
    print(f"  Local address: {caf.address.house_or_flat}, {caf.address.street_or_village}, {caf.address.locality_or_tehsil}, {caf.address.city_or_district}, {caf.address.state} - {caf.address.pin_code}")
    if caf.permanent_address:
        print(f"  Permanent address: {caf.permanent_address.house_or_flat}, {caf.permanent_address.street_or_village}, {caf.permanent_address.locality_or_tehsil}, {caf.permanent_address.city_or_district}, {caf.permanent_address.state} - {caf.permanent_address.pin_code}")
    print(f"  POI type: {caf.poi_poa.photo_id_type} (Doc No: {caf.poi_poa.photo_id_number})")
    print(f"  POA type: {caf.poi_poa.address_proof_type} (Doc No: {caf.poi_poa.address_proof_number})")
    if caf.pos_retailer:
        print(f"  POS / Retailer name: {caf.pos_retailer.retailer_name}")
        print(f"  POS / Retailer number: {caf.pos_retailer.retailer_number}")
        print(f"  POS / Retailer address: {caf.pos_retailer.retailer_address} (Pin: {caf.pos_retailer.retailer_pincode})")
    if caf.ev_officer:
        print(f"  EV officer details: Name={caf.ev_officer.officer_name}, Designation={caf.ev_officer.designation}, EmpID={caf.ev_officer.employee_id}, Date={caf.ev_officer.activation_date}")
    print(f"  CAF Subscriber Category: {caf.identifiers.subscriber_status}")
    print(f"  CAF Allocated Mobile: {caf.identifiers.allocated_mobile_number}")
    print(f"Attached Proofs Count: {len(dossier_record.attached_id_proofs)}")
    for i, proof in enumerate(dossier_record.attached_id_proofs):
        print(f"  Proof #{i+1}: Type={proof.doc_type.value}, Number={proof.doc_number_masked}, Holder={proof.holder_name}, Relative={proof.father_or_husband_name}")
    print(f"Cross-Document Verification:")
    print(f"  Verdict: {dossier_record.cross_document_match.verdict}")
    print(f"  Overall Score: {dossier_record.cross_document_match.overall_cross_match_score}")
    print(f"  Name Match: {dossier_record.cross_document_match.name_match_status} ({dossier_record.cross_document_match.name_similarity_score})")
    print(f"  Father Name Match: {dossier_record.cross_document_match.father_name_match_status} ({dossier_record.cross_document_match.father_name_similarity_score})")
    print(f"  ID Number Matches CAF POI: {dossier_record.cross_document_match.id_number_matches_caf_poi}")
    print(f"  Address Overlap: {dossier_record.cross_document_match.address_overlap_score}")
    print(f"Saved JSON to: {json2_path}")
    print("=" * 80)

if __name__ == "__main__":
    evaluate_samples()
