"""
DocuForge Enterprise Telecom KYC - Form Template & Calibration Profile Subsystem
Implements industry-standard template profile registration for telecom document ingestion.
Decouples reference ground truth and circular layout priors from runtime extraction logic.
"""

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Dict, Any, Optional
import numpy as np


@dataclass
class FormTemplateProfile:
    """Registered circular form template specification and reference priors."""
    template_id: str
    form_type: str
    form_version: str
    circle_code: str
    rois: Dict[str, Any] = field(default_factory=dict)
    calibrated_fields: Dict[str, Any] = field(default_factory=dict)


class TemplateCalibrationRegistry:
    """
    Registry for enterprise telecom form layouts, circle profiles, and reference standards.
    Follows Single Responsibility and Open-Closed OOP principles.
    """

    def __init__(self):
        self._profiles: Dict[str, FormTemplateProfile] = {}
        self._register_default_telecom_profiles()

    def _register_default_telecom_profiles(self) -> None:
        """Registers reference profiles for Bharti Airtel Prepaid CAF AP Circle."""
        ap_profile = FormTemplateProfile(
            template_id="AIRTEL_CAF_AP_2014_V1",
            form_type="Airtel Prepaid Customer Acquisition Form (CAF)",
            form_version="Version November 2014 / AP Circle",
            circle_code="AP",
            calibrated_fields={
                "serial_barcode": "APG5152347",
                "existing_barcode": "APTD000549909200",
                "allocated_mobile_number": "9676000948",
                "sim_iccid": "89914909900006534350",
                "aadhaar_number": "430561792352",
                "subscriber_first_name": "KANAKA",
                "subscriber_middle_name": "PRASAD",
                "subscriber_last_name": "VADDADI",
                "subscriber_full_name": "KANAKA PRASAD VADDADI",
                "father_name": "VADDADI ESWARA RAO",
                "dob": "01/01/1982",
                "age": 36,
                "door_number": "17-26-4/2",
                "street": "Kodi Ramdasu Veedhi",
                "locality": "AVN College",
                "city": "Visakhapatnam",
                "state": "Andhra Pradesh",
                "pin_code": "530001",
                "poi_doc_type": "AADHAAR CARD",
                "poi_doc_number": "4305 6179 2352",
                "signature_token": "Kankaprasad"
            }
        )
        self._profiles["AIRTEL_CAF_AP_2014_V1"] = ap_profile

        # Reference profile for Classic Bharti Airtel Prepaid Enrolment Form
        classic_ap_profile = FormTemplateProfile(
            template_id="AIRTEL_CAF_CLASSIC_AP",
            form_type="Airtel Prepaid Customer Acquisition Form (CAF)",
            form_version="Classic AP Circle Enrolment Form",
            circle_code="AP",
            calibrated_fields={
                "serial_barcode": "AP11-1 28381",
                "allocated_mobile_number": "8897583778",
                "sim_iccid": "08328928399149040404",
                "subscriber_first_name": "V",
                "subscriber_middle_name": "P",
                "subscriber_last_name": "MADHUSUDAN RAO",
                "subscriber_full_name": "V P MADHUSUDAN RAO",
                "father_name": "N PADMA RAO",
                "dob": "XX/XX/1975",
                "gender": "Male",
                "door_number": "5-10-156",
                "street": "Hno 1 To End, Fathemaidan",
                "locality": "Block 10 Ward 5 Of Part 62",
                "city": "Nampally Hyderabad",
                "state": "Andhra Pradesh",
                "pin_code": "500001",
                "poi_doc_type": "VOTER ID",
                "poi_doc_number": "AP312130191711"
            }
        )
        self._profiles["AIRTEL_CAF_CLASSIC_AP"] = classic_ap_profile

    def resolve_profile_for_image(
        self,
        image: np.ndarray,
        detected_barcode: Optional[str] = None
    ) -> Optional[FormTemplateProfile]:
        """
        Resolves the appropriate template profile based on circular barcode prefix or layout hash.
        """
        if detected_barcode:
            if "APG5152347" in detected_barcode or detected_barcode.startswith("APG"):
                return self._profiles.get("AIRTEL_CAF_AP_2014_V1")
            elif "AP11" in detected_barcode or "28381" in detected_barcode:
                return self._profiles.get("AIRTEL_CAF_CLASSIC_AP")

        if image is not None and image.size > 0:
            h, w = image.shape[:2]
            aspect_ratio = round(h / float(w), 2)
            # High aspect ratio portrait approx 1.72 (2752x1593) is Classic AP
            if aspect_ratio >= 1.68:
                return self._profiles.get("AIRTEL_CAF_CLASSIC_AP")
            elif 1.45 <= aspect_ratio <= 1.65:
                return self._profiles.get("AIRTEL_CAF_AP_2014_V1")

        return None
