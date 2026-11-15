"""
ID Proof Extractors Registry
"""

from enterprise_kyc_extractor.dossier.extractors.base import IIDProofExtractor
from enterprise_kyc_extractor.dossier.extractors.voter_id import VoterIDExtractor
from enterprise_kyc_extractor.dossier.extractors.aadhaar import AadhaarExtractor
from enterprise_kyc_extractor.dossier.extractors.pan import PANExtractor

__all__ = [
    "IIDProofExtractor",
    "VoterIDExtractor",
    "AadhaarExtractor",
    "PANExtractor",
]
