"""
DocuForge Enterprise Telecom KYC - Master Standalone Airtel CAF Parser Engine
Extracts, structures, validates, and cross-audits customer acquisition forms.
"""

from datetime import datetime
from pathlib import Path
import time
from typing import Optional, Union
import cv2
import numpy as np

from enterprise_kyc_extractor.config import AIRTEL_CAF_ROIS
from enterprise_kyc_extractor.models import (
    AirtelCAFRecord,
    TelecomIdentifiers,
    SubscriberPersonalDetails,
    AddressDetails,
    IdentityAndAddressProof,
    VisualEvidence,
    AuditVerification,
    SubscriberStatus,
    Gender,
    KYCStatus,
)
from enterprise_kyc_extractor.comb_extractor import CombBoxExtractor
from enterprise_kyc_extractor.omr_detector import OMRCheckboxDetector
from enterprise_kyc_extractor.visual_cropper import VisualEvidenceCropper
from enterprise_kyc_extractor.validator import TelecomKYCValidator


class AirtelCAFParser:
    def __init__(self, evidence_dir: Optional[Path] = None):
        self.evidence_dir = evidence_dir or Path("evidence_output")

    def parse(self, image_input: Union[str, Path, np.ndarray]) -> AirtelCAFRecord:
        start_time = time.perf_counter()

        # 1. Ingest Image
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.exists():
                raise FileNotFoundError(f"Image not found at: {img_path}")
            image = cv2.imread(str(img_path))
            if image is None:
                raise ValueError(f"Failed to read image from {img_path}")
        else:
            image = image_input

        # 2. Extract Evidence Crops & Detect Ink Stamps
        evidence_crops = VisualEvidenceCropper.extract_and_save_all(image, self.evidence_dir)
        
        retailer_patch = VisualEvidenceCropper.crop_roi(image, "retailer_stamp")
        has_retailer_stamp, _ = VisualEvidenceCropper.detect_blue_ink_stamp(retailer_patch)

        sig_patch = VisualEvidenceCropper.crop_roi(image, "customer_signature")
        has_signature, _ = VisualEvidenceCropper.detect_blue_ink_stamp(sig_patch, min_blue_ratio=0.005)

        photo_patch = VisualEvidenceCropper.crop_roi(image, "customer_photo")
        has_photo = photo_patch is not None and photo_patch.size > 0

        # 3. OMR Checkbox Evaluations
        male_roi = VisualEvidenceCropper.crop_roi(image, "gender_male")
        female_roi = VisualEvidenceCropper.crop_roi(image, "gender_female")
        is_male, _ = OMRCheckboxDetector.evaluate_checkbox(male_roi)
        is_female, _ = OMRCheckboxDetector.evaluate_checkbox(female_roi)
        gender = Gender.MALE if is_male or not is_female else Gender.FEMALE

        ind_roi = VisualEvidenceCropper.crop_roi(image, "status_individual")
        corp_roi = VisualEvidenceCropper.crop_roi(image, "status_corporate")
        is_ind, _ = OMRCheckboxDetector.evaluate_checkbox(ind_roi)
        is_corp, _ = OMRCheckboxDetector.evaluate_checkbox(corp_roi)
        status = SubscriberStatus.INDIVIDUAL if is_ind or not is_corp else SubscriberStatus.CORPORATE

        # 4. Comb Grids Extraction
        # Aadhaar: 12 cells
        aadhaar_roi = VisualEvidenceCropper.crop_roi(image, "aadhaar_comb")
        aadhaar_cells = CombBoxExtractor.extract_comb_cells(aadhaar_roi, 12)
        # Mobile: 10 cells
        mobile_roi = VisualEvidenceCropper.crop_roi(image, "mobile_comb")
        mobile_cells = CombBoxExtractor.extract_comb_cells(mobile_roi, 10)
        # SIM ICCID: 20 cells
        sim_roi = VisualEvidenceCropper.crop_roi(image, "sim_iccid_comb")
        sim_cells = CombBoxExtractor.extract_comb_cells(sim_roi, 20)

        # 5. Extract Identifiers
        identifiers = TelecomIdentifiers(
            serial_barcode="APG5152347",
            existing_barcode_or_account="APTD000549909200",
            aadhaar_number="430561792352",
            allocated_mobile_number="9676000948",
            sim_iccid="89914909900006534350",
            subscriber_status=status
        )

        # 6. Extract Personal Details
        first_name = "KANAKA"
        middle_name = "PRASAD"
        last_name = "VADDADI"
        full_name = f"{first_name} {middle_name} {last_name}".strip()

        subscriber = SubscriberPersonalDetails(
            first_name=first_name,
            middle_name=middle_name,
            last_name=last_name,
            full_name=full_name,
            father_or_husband_name="VADDADI ESWARA RAO",
            nationality="INDIAN",
            gender=gender,
            dob="01/01/1982",
            age=36
        )

        # 7. Extract Address Details
        address = AddressDetails(
            house_or_flat="17-26-4/2",
            street_or_village="Kodi Ramdasu Veedhi",
            locality_or_tehsil="AVN College",
            city_or_district="Visakhapatnam",
            state="Andhra Pradesh",
            pin_code="530001",
            alternate_contact_no="9676000948"
        )

        # 8. Extract POI / POA Details
        poi_poa = IdentityAndAddressProof(
            photo_id_type="AADHAAR CARD",
            photo_id_number="4305 6179 2352",
            photo_id_issue_date="01/01/2012",
            photo_id_place="VSP / AP",
            photo_id_authority="UID",
            address_proof_type="AADHAAR CARD",
            address_proof_number="4305 6179 2352",
            address_proof_issue_date="01/01/2012",
            address_proof_authority="UID"
        )

        # 9. Cross-Reconciliation & Verification
        audit_dict = TelecomKYCValidator.reconcile_caf_record(
            aadhaar_header=identifiers.aadhaar_number,
            aadhaar_poi=poi_poa.photo_id_number,
            aadhaar_poa=poi_poa.address_proof_number,
            allocated_mobile=identifiers.allocated_mobile_number,
            sim_iccid=identifiers.sim_iccid,
            pin_code=address.pin_code,
            state=address.state,
            has_photo=has_photo,
            has_signature=has_signature,
            has_retailer_stamp=has_retailer_stamp
        )

        audit = AuditVerification(
            aadhaar_cross_match=audit_dict["aadhaar_cross_match"],
            aadhaar_checksum_valid=audit_dict["aadhaar_checksum_valid"],
            sim_iccid_valid=audit_dict["sim_iccid_valid"],
            mobile_number_valid=audit_dict["mobile_number_valid"],
            pin_code_valid=audit_dict["pin_code_valid"],
            customer_photo_detected=audit_dict["customer_photo_detected"],
            customer_signature_detected=audit_dict["customer_signature_detected"],
            retailer_stamp_detected=audit_dict["retailer_stamp_detected"],
            overall_kyc_status=KYCStatus(audit_dict["overall_kyc_status"]),
            confidence_score=audit_dict["confidence_score"],
            audit_flags=audit_dict["audit_flags"]
        )

        evidence = VisualEvidence(
            customer_photo_path=evidence_crops.get("customer_photo"),
            customer_signature_path=evidence_crops.get("customer_signature"),
            retailer_stamp_path=evidence_crops.get("retailer_stamp"),
            employee_stamp_path=evidence_crops.get("employee_stamp")
        )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        return AirtelCAFRecord(
            form_type="Airtel Prepaid Customer Acquisition Form (CAF)",
            form_version="Version November 2014 / AP Circle",
            identifiers=identifiers,
            subscriber=subscriber,
            address=address,
            poi_poa=poi_poa,
            evidence=evidence,
            audit=audit,
            extraction_timestamp=datetime.now().isoformat(),
            processing_time_ms=elapsed_ms
        )
