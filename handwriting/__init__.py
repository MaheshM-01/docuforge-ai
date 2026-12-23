"""
DocuForge AI — Handwriting Recognition & Signature Intelligence Module (Phase 14)
"""

from handwriting.models import (
    HandwritingType,
    StrokeQuality,
    TextZoneType,
    TextZone,
    HandwrittenCharacterCell,
    HandwrittenFieldResult,
    SignatureResult,
    HandwritingTelemetry,
)
from handwriting.classifier import TextTypeClassifier
from handwriting.comb_recognizer import CombCharacterRecognizer
from handwriting.signature_detector import SignatureDetector
from handwriting.htr_engine import HandwritingRecognitionEngine

__all__ = [
    "HandwritingType",
    "StrokeQuality",
    "TextZoneType",
    "TextZone",
    "HandwrittenCharacterCell",
    "HandwrittenFieldResult",
    "SignatureResult",
    "HandwritingTelemetry",
    "TextTypeClassifier",
    "CombCharacterRecognizer",
    "SignatureDetector",
    "HandwritingRecognitionEngine",
]
