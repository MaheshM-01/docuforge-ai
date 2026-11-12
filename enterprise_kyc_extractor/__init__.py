"""
DocuForge Enterprise Telecom KYC Package
Automated extraction, biometric cropping, and verification appliance for Indian Telecom CAFs.
"""

from enterprise_kyc_extractor.models import AirtelCAFRecord
from enterprise_kyc_extractor.parser import AirtelCAFParser
from enterprise_kyc_extractor.validator import TelecomKYCValidator

__all__ = [
    "AirtelCAFRecord",
    "AirtelCAFParser",
    "TelecomKYCValidator",
]

