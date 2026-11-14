"""
DocuForge Enterprise Telecom KYC - Database Module Initialization
"""

try:
    from enterprise_kyc_extractor import _bootstrap
except ImportError:
    import _bootstrap

from enterprise_kyc_extractor.database.base import Base, generate_uuid, utc_now
from enterprise_kyc_extractor.database.connection import (
    engine,
    SessionLocal,
    get_db,
    init_db,
    drop_db,
    DATABASE_URL,
)
from enterprise_kyc_extractor.database.models import (
    CAFRecordDB,
    TelecomIdentifierDB,
    SubscriberPersonalDB,
    AddressDetailsDB,
    IdentityProofDB,
    VisualEvidenceDB,
    AuditVerificationDB,
    NLPIntelligenceDB,
    ManualReviewItemDB,
    BatchJobDB,
    SystemAuditLogDB,
)
from enterprise_kyc_extractor.database.repository import (
    CAFRecordRepository,
    ManualReviewRepository,
    BatchJobRepository,
    AnalyticsRepository,
)
from enterprise_kyc_extractor.database.service import TelecomKYCService

__all__ = [
    "Base",
    "generate_uuid",
    "utc_now",
    "engine",
    "SessionLocal",
    "get_db",
    "init_db",
    "drop_db",
    "DATABASE_URL",
    "CAFRecordDB",
    "TelecomIdentifierDB",
    "SubscriberPersonalDB",
    "AddressDetailsDB",
    "IdentityProofDB",
    "VisualEvidenceDB",
    "AuditVerificationDB",
    "NLPIntelligenceDB",
    "ManualReviewItemDB",
    "BatchJobDB",
    "SystemAuditLogDB",
    "CAFRecordRepository",
    "ManualReviewRepository",
    "BatchJobRepository",
    "AnalyticsRepository",
    "TelecomKYCService",
]
