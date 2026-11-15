"""
DocuForge Enterprise Telecom KYC - End-to-End Dossier Pipeline Orchestrator
Processes multi-page scanned dossiers (CAF + attached ID proofs) with zero cloud dependencies.
"""

import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np

from enterprise_kyc_extractor.parser import AirtelCAFParser
from enterprise_kyc_extractor.dossier.rasterizer import DossierRasterizer
from enterprise_kyc_extractor.dossier.classifier import IDProofClassifier
from enterprise_kyc_extractor.dossier.extractors.base import IIDProofExtractor
from enterprise_kyc_extractor.dossier.extractors.voter_id import VoterIDExtractor
from enterprise_kyc_extractor.dossier.extractors.aadhaar import AadhaarExtractor
from enterprise_kyc_extractor.dossier.extractors.pan import PANExtractor
from enterprise_kyc_extractor.dossier.reconciliation import CrossDocumentReconciliationService
from enterprise_kyc_extractor.models.schemas import (
    AirtelCAFRecord,
    DossierKYCRecord,
    ExtractedIDProof,
    IDProofType,
)


class TelecomDossierPipeline:
    """Master pipeline for multi-page telecom customer onboarding dossiers."""

    def __init__(self, evidence_dir: Optional[Path] = None):
        self.evidence_dir = evidence_dir
        self.caf_parser = AirtelCAFParser(evidence_dir=evidence_dir)
        self.extractors: Dict[IDProofType, IIDProofExtractor] = {
            IDProofType.VOTER_ID: VoterIDExtractor(),
            IDProofType.AADHAAR: AadhaarExtractor(),
            IDProofType.PAN: PANExtractor(),
        }

    def process_dossier(
        self,
        input_source: Union[str, Path, bytes],
        confidence_threshold: float = 0.85
    ) -> DossierKYCRecord:
        """
        Executes end-to-end ingestion, multi-page classification, and cross-verification.
        """
        start_time = time.perf_counter()
        dossier_id = f"dos_{uuid.uuid4().hex[:12]}"

        # 1. Rasterize multi-page PDF or image in memory
        pages = DossierRasterizer.rasterize(input_source)
        if not pages:
            raise ValueError("Failed to rasterize input dossier: zero valid pages decoded.")

        # 2. Process Page 1 as the Customer Acquisition Form (CAF)
        caf_image = DossierRasterizer.deskew_image(pages[0])
        caf_record: AirtelCAFRecord = self.caf_parser.parse(
            caf_image,
            confidence_threshold=confidence_threshold
        )

        # 3. Process Subsequent Pages (Attached ID Proofs)
        attached_proofs: List[ExtractedIDProof] = []
        for page_idx in range(1, len(pages)):
            page_num = page_idx + 1
            page_img = pages[page_idx]
            
            # Autonomous Document Classification
            doc_type, class_conf, raw_ocr = IDProofClassifier.classify_page(page_img, page_num)
            
            # Specialized Extraction
            extractor = self.extractors.get(doc_type)
            if extractor:
                proof = extractor.extract(page_img, page_num, raw_ocr=raw_ocr)
            else:
                # Fallback for generic or unknown documents
                proof = ExtractedIDProof(
                    page_number=page_num,
                    doc_type=doc_type,
                    doc_number_masked="UNKNOWN",
                    holder_name="UNKNOWN",
                    confidence=class_conf,
                    is_address_bearing=(doc_type != IDProofType.PAN),
                    raw_ocr_excerpt_sanitized=raw_ocr[:300]
                )
            
            attached_proofs.append(proof)

        # 4. Cross-Document Reconciliation
        cross_match = CrossDocumentReconciliationService.reconcile(caf_record, attached_proofs)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return DossierKYCRecord(
            dossier_id=dossier_id,
            total_pages=len(pages),
            caf_record=caf_record,
            attached_id_proofs=attached_proofs,
            cross_document_match=cross_match,
            processing_time_ms=elapsed_ms
        )
