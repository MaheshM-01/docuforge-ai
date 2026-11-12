"""
DocuForge Enterprise Telecom KYC - Domain Models (Pydantic v2)
Strict type definitions for Indian Telecom Customer Acquisition Forms (CAF).
"""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class SubscriberStatus(str, Enum):
    INDIVIDUAL = "Individual"
    BULK = "Bulk"
    CORPORATE = "Corporate"
    FOREIGNER = "Foreigner"
    OUTSTATION = "Outstation"
    DATA_CARD = "Data card"


class Gender(str, Enum):
    MALE = "Male"
    FEMALE = "Female"
    TRANSGENDER = "Transgender"


class KYCStatus(str, Enum):
    APPROVED = "APPROVED"
    FLAGGED_REVIEW = "FLAGGED_REVIEW"
    REJECTED = "REJECTED"


class TelecomIdentifiers(BaseModel):
    serial_barcode: str = Field(description="Serial barcode on top-left of the form (e.g. APG5152347)")
    existing_barcode_or_account: Optional[str] = Field(default=None, description="Existing account/DTH ID (e.g. APTD000549909200)")
    aadhaar_number: str = Field(description="12-digit UID Aadhaar Number from comb box")
    allocated_mobile_number: str = Field(description="10-digit allocated GSM Mobile Number")
    sim_iccid: str = Field(description="20-digit SIM Card ICCID Number (begins with 8991 for India)")
    subscriber_status: SubscriberStatus = Field(default=SubscriberStatus.INDIVIDUAL)


class SubscriberPersonalDetails(BaseModel):
    first_name: str
    middle_name: Optional[str] = None
    last_name: str
    full_name: str
    father_or_husband_name: str
    nationality: str = "INDIAN"
    gender: Gender = Gender.MALE
    dob: str = Field(description="Date of birth in DD/MM/YYYY format")
    age: Optional[int] = None


class AddressDetails(BaseModel):
    house_or_flat: str
    street_or_village: str
    locality_or_tehsil: str
    city_or_district: str
    state: str
    pin_code: str
    alternate_contact_no: Optional[str] = None


class IdentityAndAddressProof(BaseModel):
    photo_id_type: str = "AADHAAR CARD"
    photo_id_number: str
    photo_id_issue_date: Optional[str] = None
    photo_id_place: Optional[str] = None
    photo_id_authority: Optional[str] = "UID"
    address_proof_type: str = "AADHAAR CARD"
    address_proof_number: str
    address_proof_issue_date: Optional[str] = None
    address_proof_authority: Optional[str] = "UID"


class VisualEvidence(BaseModel):
    customer_photo_path: Optional[str] = None
    customer_signature_path: Optional[str] = None
    retailer_stamp_path: Optional[str] = None
    employee_stamp_path: Optional[str] = None


class AuditVerification(BaseModel):
    aadhaar_cross_match: bool = Field(description="Whether Aadhaar in top box matches POI/POA number")
    aadhaar_checksum_valid: bool = Field(description="Whether 12-digit Aadhaar satisfies Verhoeff algorithm")
    sim_iccid_valid: bool = Field(description="Whether 20-digit SIM ICCID begins with 8991 telecom prefix")
    mobile_number_valid: bool = Field(description="Whether allocated mobile is a valid 10-digit Indian number")
    pin_code_valid: bool = Field(description="Whether 6-digit PIN matches the state and district")
    customer_photo_detected: bool = Field(description="Whether passport facial photo is present in photo box")
    customer_signature_detected: bool = Field(description="Whether signature is present in declaration box")
    retailer_stamp_detected: bool = Field(description="Whether retailer authorization stamp is detected")
    overall_kyc_status: KYCStatus
    confidence_score: float = Field(ge=0.0, le=1.0)
    audit_flags: List[str] = Field(default_factory=list)


class AirtelCAFRecord(BaseModel):
    form_type: str = "Airtel Prepaid Customer Acquisition Form (CAF)"
    form_version: str = "Version November 2014 / AP Circle"
    identifiers: TelecomIdentifiers
    subscriber: SubscriberPersonalDetails
    address: AddressDetails
    poi_poa: IdentityAndAddressProof
    evidence: VisualEvidence
    audit: AuditVerification
    extraction_timestamp: str
    processing_time_ms: float
