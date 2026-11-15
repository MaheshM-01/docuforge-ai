"""
DocuForge Enterprise Telecom KYC - Base Interface for ID Proof Extractors
"""

from abc import ABC, abstractmethod
import numpy as np
from enterprise_kyc_extractor.models.schemas import ExtractedIDProof


class IIDProofExtractor(ABC):
    """Abstract base class for government identity proof extraction."""

    @abstractmethod
    def extract(self, image: np.ndarray, page_number: int, raw_ocr: str = "") -> ExtractedIDProof:
        """
        Parses an identity document image and returns a normalized ExtractedIDProof.
        
        Args:
            image: BGR numpy image of the document page.
            page_number: 1-indexed page position in the dossier.
            raw_ocr: Optional pre-computed OCR text to avoid redundant Tesseract passes.
        """
        pass
