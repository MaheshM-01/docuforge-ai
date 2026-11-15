"""
DocuForge Enterprise Telecom KYC - Multi-Page Dossier & Cross-Document Verification Package
"""

from enterprise_kyc_extractor import _bootstrap
from enterprise_kyc_extractor.dossier.rasterizer import DossierRasterizer
from enterprise_kyc_extractor.dossier.classifier import IDProofClassifier
from enterprise_kyc_extractor.dossier.reconciliation import CrossDocumentReconciliationService
from enterprise_kyc_extractor.dossier.pipeline import TelecomDossierPipeline

__all__ = [
    "DossierRasterizer",
    "IDProofClassifier",
    "CrossDocumentReconciliationService",
    "TelecomDossierPipeline",
]
