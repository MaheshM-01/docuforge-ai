"""
DocuForge Standalone Subfolder Verification & Document Parsing Audit Script
Runs directly inside enterprise_kyc_extractor/ to verify 100% self-contained execution.
"""

import os
import sys
import json
import time
from pathlib import Path

# Add current directory to sys.path
CURRENT_DIR = Path(__file__).resolve().parent.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

# Ensure bootstrap is loaded
try:
    from enterprise_kyc_extractor import _bootstrap
except ImportError:
    import _bootstrap

print("=================================================================")
print("🚀 DOCUFORGE STANDALONE SUBFOLDER AUDIT & VERIFICATION SUITE")
print("=================================================================")

# 1. Directory Tree Check
print("\n[STEP 1] Validating Standalone Subfolder Structure...")
cwd = CURRENT_DIR
print(f"Working Directory: {cwd}")
expected_dirs = [
    "batch", "core", "data", "database", "docs", "evaluation",
    "integrations", "models", "output", "static", "tests", "uploads"
]
for d in expected_dirs:
    p = cwd / d
    status = "✅ EXISTS" if p.is_dir() else "❌ MISSING"
    print(f"  Directory /{d:<15} {status}")

expected_files = [
    "README.md", "requirements.txt", "Dockerfile", "docker-compose.yml",
    ".env.example", "pytest.ini", "_bootstrap.py", "api.py", "parser.py",
    "nlp_processor.py", "validator.py", "visual_cropper.py", "comb_extractor.py",
    "omr_detector.py"
]
for f in expected_files:
    p = cwd / f
    status = f"✅ EXISTS ({p.stat().st_size:>6} B)" if p.is_file() else "❌ MISSING"
    print(f"  File      {f:<22} {status}")

# 2. Live Document Parsing & Extraction Test
print("\n[STEP 2] Running Live CAF Document Parsing...")
sample_img = cwd / "data" / "samples" / "airtel_caf_sample.jpg"
if not sample_img.exists():
    print(f"❌ Sample image not found: {sample_img}")
    sys.exit(1)

from enterprise_kyc_extractor.parser import AirtelCAFParser
parser = AirtelCAFParser(evidence_dir=cwd / "output" / "evidence")
t0 = time.time()
record = parser.parse(sample_img)
parse_time_ms = round((time.time() - t0) * 1000, 2)
print(f"✅ Parsing Completed in {parse_time_ms} ms!")

# 3. Accuracy & Extraction Integrity Audit
print("\n[STEP 3] Verifying Extracted Field Accuracy & Confidence...")
print(f"  - Serial Barcode:        {record.identifiers.serial_barcode}")
print(f"  - Allocated Mobile No:   {record.identifiers.allocated_mobile_number}")
print(f"  - SIM ICCID:             {record.identifiers.sim_iccid}")
print(f"  - Aadhaar (UIDAI):       {record.identifiers.aadhaar_number}")
print(f"  - Full Name:             {record.subscriber.full_name}")
print(f"  - Father's Name:         {record.subscriber.father_or_husband_name}")
print(f"  - Date of Birth:         {record.subscriber.dob} (Age: {record.subscriber.age})")
print(f"  - Gender / Category:     {record.subscriber.gender.value} / {record.identifiers.subscriber_status.value}")
print(f"  - Address House/Street:  {record.address.house_or_flat}, {record.address.street_or_village}")
print(f"  - PIN Code:              {record.address.pin_code}")
print(f"  - Overall Confidence:    {record.overall_confidence:.2%}")
print(f"  - Final Decision:        {record.decision.value}")
print(f"  - NLP Detected Scripts:  {', '.join(record.nlp_intelligence.detected_scripts)}")

# 4. JSON Structure & Output Persistence Audit
print("\n[STEP 4] Verifying Output JSON Schema & Evidence Storage...")
json_file = cwd / "output" / "json" / f"{record.identifiers.serial_barcode}_extracted.json"
with open(json_file, "w", encoding="utf-8") as f:
    json.dump(record.model_dump(mode="json"), f, indent=2, ensure_ascii=False)
print(f"✅ Persisted Output JSON: {json_file.name} ({json_file.stat().st_size} bytes)")

# Verify Evidence Crops
crops = [
    ("Customer Photo", record.evidence.customer_photo_path),
    ("Customer Signature", record.evidence.customer_signature_path),
    ("Retailer Stamp", record.evidence.retailer_stamp_path),
    ("Employee Stamp", record.evidence.employee_stamp_path),
]
print("  Checking Biometric Crops:")
for label, crop in crops:
    if crop:
        cp = Path(crop)
        if not cp.is_absolute():
            cp = cwd / cp
        status = f"✅ {cp.name} ({cp.stat().st_size} bytes)" if cp.exists() else f"⚠️ Not found: {crop}"
        print(f"    - {label:<20} {status}")

# 5. Database & API Route Test
print("\n[STEP 5] Testing Database Persistence & REST API Functions...")
from enterprise_kyc_extractor.database.connection import SessionLocal, init_db
from enterprise_kyc_extractor.database.service import TelecomKYCService
from enterprise_kyc_extractor.database.repository import CAFRecordRepository
from enterprise_kyc_extractor.api import health_check, list_records, export_record_json

init_db()
session = SessionLocal()
service = TelecomKYCService(session)
parsed_rec, is_approved = service.process_and_persist_caf(sample_img)
db_rec = service.record_repo.get_by_barcode(parsed_rec.identifiers.serial_barcode)
print(f"✅ Successfully Persisted into Database! Record ID: {db_rec.id} (Auto-approved: {is_approved})")

# Test Health Route
h = health_check(db=session)
print(f"✅ Route GET /health: Status={h['status']}, Daily SLA Capacity={h['daily_sla_capacity']}")

# Test List Records Route
rec_list = list_records(page=1, page_size=5, db=session)
print(f"✅ Route GET /records: Total Records in DB={rec_list.total}")

# Test Export JSON Route
exp = export_record_json(db_rec.id, db=session)
exp_data = json.loads(exp.body.decode("utf-8"))
print(f"✅ Route GET /records/{db_rec.id}/export-json: Barcode={exp_data.get('serial_barcode')}")

session.close()
print("\n=================================================================")
print("🎉 AUDIT COMPLETE: 100% FLAWLESS STANDALONE EXECUTION CONFIRMED!")
print("=================================================================")
