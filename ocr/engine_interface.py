"""
Universal AI Document Intelligence Platform — Base OCR Engine Interface
Defines the abstract interface and contracts for deterministic, neural,
and simulated optical character recognition engines.
"""

from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional
import numpy as np

from ocr.models import OCRPageResult, OCRRequest


class BaseOCREngine(ABC):
    """
    Abstract base class for all OCR engines in DocuForge AI.
    Guarantees consistent method signatures, error handling, and audit reporting.
    """

    def __init__(self, engine_name: str, version: Optional[str] = None):
        self.engine_name = engine_name
        self.version = version

    @abstractmethod
    def extract_text(
        self,
        image: np.ndarray,
        page_number: int = 1,
        language: str = "en",
    ) -> OCRPageResult:
        """
        Execute text detection and recognition on an input image array (BGR or Grayscale).

        Args:
            image: numpy ndarray representing preprocessed document page image.
            page_number: 1-based page sequence number.
            language: ISO language code (e.g. 'en', 'hi').

        Returns:
            OCRPageResult containing detected words, lines, confidence scores, and bounding boxes.
        """
        pass

    @abstractmethod
    def detect_orientation(self, image: np.ndarray) -> Tuple[int, float]:
        """
        Detect upright orientation of the document page.

        Args:
            image: numpy ndarray image.

        Returns:
            Tuple of (angle_degrees, confidence) where angle in [0, 90, 180, 270].
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """
        Verify whether engine dependencies, drivers, and model weights are installed and ready.
        Returns False if dependencies or model files are missing.
        """
        pass

    @abstractmethod
    def get_engine_metadata(self) -> Dict[str, Any]:
        """Return diagnostic metadata regarding engine capabilities and hardware state."""
        pass

    def validate_image_input(self, image: np.ndarray) -> None:
        """Validate that input image is a non-empty, valid numpy array."""
        if image is None:
            raise ValueError("OCR input image cannot be None")
        if not isinstance(image, np.ndarray):
            raise TypeError(f"OCR input image must be a numpy.ndarray, got {type(image)}")
        if image.size == 0:
            raise ValueError("OCR input image is empty (zero dimensions)")
        if len(image.shape) not in (2, 3):
            raise ValueError(f"OCR image must have 2 or 3 dimensions, got shape {image.shape}")
