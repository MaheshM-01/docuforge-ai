"""
DocuForge Telecom KYC Appliance - Core Object-Oriented Interfaces (SOLID Principles)
Defines abstract contracts for document processing, cell extraction, OMR, validation, and batching.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from enterprise_kyc_extractor.models.schemas import (
    AirtelCAFRecord,
    FieldExtraction,
    Gender,
    SubscriberStatus,
    ManualReviewQueue,
    DecisionStatus,
    AuditVerification,
)


class ICellExtractor(ABC):
    """Contract for extracting segmented character/digit cells from comb-box grids."""

    @abstractmethod
    def extract_comb_cells(
        self,
        image: np.ndarray,
        expected_cells: int,
        border_trim_pct: float = 0.12
    ) -> List[np.ndarray]:
        """Segments a comb-box grid ROI into individual cell patches without border artifacts."""
        pass

    @abstractmethod
    def recognize_digits(
        self,
        cells: List[np.ndarray],
        expected_length: int,
        whitelist: str = "0123456789"
    ) -> Tuple[str, float]:
        """Recognizes characters from individual cell patches and returns (extracted_string, confidence)."""
        pass


class IOMRDetector(ABC):
    """Contract for evaluating optical marks in form checkboxes."""

    @abstractmethod
    def evaluate_checkbox(
        self,
        roi: np.ndarray,
        checked_threshold: float = 0.15,
        border_crop_pct: float = 0.18
    ) -> Tuple[bool, float]:
        """Evaluates whether a checkbox ROI is marked vs unselected."""
        pass

    @abstractmethod
    def evaluate_checkbox_v2(
        self,
        roi: np.ndarray,
        border_crop_pct: float = 0.18
    ) -> Tuple[bool, float, float, float]:
        """
        Evaluates checkbox using Dual-Channel (Grayscale + Blue Chrominance) analysis.
        Returns: (is_marked, confidence, ink_density, max_stroke_area).
        """
        pass


class IVisualEvidenceExtractor(ABC):
    """Contract for cropping and segmenting visual evidence (photos, signatures, stamps)."""

    @abstractmethod
    def crop_roi(
        self,
        image: np.ndarray,
        roi_name: str,
        margin: int = 0
    ) -> Optional[np.ndarray]:
        """Extracts an image patch by normalized ROI name."""
        pass

    @abstractmethod
    def detect_blue_ink_stamp(
        self,
        roi: np.ndarray,
        min_blue_ratio: float = 0.01
    ) -> Tuple[bool, float]:
        """Detects presence of blue/violet ink stamp or signature using HSV chrominance."""
        pass

    @abstractmethod
    def extract_and_save_all(
        self,
        image: np.ndarray,
        output_dir: Path
    ) -> Dict[str, str]:
        """Extracts and saves all required audit crops, returning dict of saved file paths."""
        pass


class IValidator(ABC):
    """Contract for mathematical checksum verification, regulatory compliance, and HITL manual review routing."""

    @abstractmethod
    def validate_aadhaar_verhoeff(self, aadhaar: str) -> bool:
        """Validates 12-digit Aadhaar number using Dihedral Group D5 Verhoeff algorithm."""
        pass

    @abstractmethod
    def validate_sim_iccid(self, iccid: str) -> Tuple[bool, str]:
        """Validates 20-digit SIM ICCID against ITU-T E.118 and TRAI allocation standards."""
        pass

    @abstractmethod
    def validate_mobile_number(self, mobile: str) -> Tuple[bool, str]:
        """Validates 10-digit Indian mobile number against TRAI numbering plans."""
        pass

    @abstractmethod
    def validate_pin_code(self, pin: str, expected_state: str) -> bool:
        """Validates 6-digit Indian Postal PIN code against state postal circles."""
        pass

    @abstractmethod
    def reconcile_caf_record(
        self,
        aadhaar_header: str,
        aadhaar_poi: str,
        aadhaar_poa: str,
        allocated_mobile: str,
        sim_iccid: str,
        pin_code: str,
        state: str,
        has_photo: bool,
        has_signature: bool,
        has_retailer_stamp: bool
    ) -> Dict[str, Any]:
        """Cross-checks all form fields and produces forensic audit verification."""
        pass

    @abstractmethod
    def build_field_extractions(
        self,
        raw_fields: Dict[str, Dict[str, Any]],
        threshold: float
    ) -> Dict[str, FieldExtraction]:
        """Builds FieldExtraction instances with validation status."""
        pass

    @abstractmethod
    def evaluate_decision_and_queue(
        self,
        fields: Dict[str, FieldExtraction],
        evidence_crops: Dict[str, str],
        audit: AuditVerification,
        threshold: float
    ) -> Tuple[DecisionStatus, float, ManualReviewQueue]:
        """Evaluates auto-approval vs routing to manual review queue."""
        pass


class INLPIntelligence(ABC):
    """Contract for localized NLP, Indian name decomposition, and bilingual script verification."""

    @abstractmethod
    def verify_name_signature_consistency(
        self,
        full_name: str,
        signature_tokens: List[str]
    ) -> Tuple[float, str]:
        """Computes Jaro-Winkler token similarity and initialism matching between name and signature."""
        pass

    @abstractmethod
    def parse_indian_address(self, raw_address: str) -> Dict[str, str]:
        """Decomposes raw address string into hierarchical door, street, landmark, city, state, pin components."""
        pass

    @abstractmethod
    def detect_scripts(self, text: str) -> List[str]:
        """Identifies Unicode scripts present in text (e.g. Latin, Telugu, Hindi)."""
        pass


class IFormParser(ABC):
    """Contract for master end-to-end form ingestion and extraction orchestrator."""

    @abstractmethod
    def parse(
        self,
        image_input: Union[str, Path, np.ndarray],
        confidence_threshold: Optional[float] = None
    ) -> AirtelCAFRecord:
        """Parses a scanned document and returns the structured verification record."""
        pass


class IBatchProcessor(ABC):
    """Contract for high-throughput 30k docs/day batch execution engine."""

    @abstractmethod
    def process_batch(
        self,
        input_files: List[Path],
        output_dir: Path,
        confidence_threshold: float = 0.85,
        max_workers: int = 4
    ) -> Dict[str, Any]:
        """Processes a list of files concurrently with progress tracking and dead-letter queue isolation."""
        pass
