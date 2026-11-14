"""
DocuForge Enterprise Telecom KYC - High-Throughput Domain Service
Orchestrates document extraction, biometric cropping, audit verification,
and atomic database persistence with transaction management.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from sqlalchemy.orm import Session

from enterprise_kyc_extractor.database.models import CAFRecordDB
from enterprise_kyc_extractor.database.repository import (
    AnalyticsRepository,
    CAFRecordRepository,
    ManualReviewRepository,
    BatchJobRepository,
)
from enterprise_kyc_extractor.models.schemas import AirtelCAFRecord
from enterprise_kyc_extractor.parser import AirtelCAFParser


class TelecomKYCService:
    """Enterprise domain service executing end-to-end KYC extraction and persistence."""

    def __init__(self, session: Session, parser: Optional[AirtelCAFParser] = None):
        self.session = session
        self.parser = parser or AirtelCAFParser()
        self.record_repo = CAFRecordRepository(session)
        self.review_repo = ManualReviewRepository(session)
        self.batch_repo = BatchJobRepository(session)
        self.analytics_repo = AnalyticsRepository(session)

    def process_and_persist_caf(
        self,
        image_path: Path,
        confidence_threshold: float = 0.85
    ) -> Tuple[AirtelCAFRecord, CAFRecordDB]:
        """
        Parses scanned CAF image, extracts all fields, evaluates confidence,
        generates crops and NLP report, and atomically saves to the database.
        """
        domain_record: AirtelCAFRecord = self.parser.parse(
            image_input=image_path,
            confidence_threshold=confidence_threshold
        )

        db_record = self.record_repo.create_from_domain_model(
            record=domain_record,
            image_path=str(image_path)
        )

        return domain_record, db_record
