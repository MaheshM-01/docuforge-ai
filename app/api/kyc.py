"""
DocuForge AI - Telecom KYC Router Mount
Delegates to Enterprise KYC Extractor API.
"""

from fastapi import APIRouter
from enterprise_kyc_extractor.api import app as kyc_app

# Router for main application integration
router = APIRouter(tags=["Enterprise Telecom KYC"])
