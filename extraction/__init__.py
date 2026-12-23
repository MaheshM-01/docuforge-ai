"""
Universal AI Document Intelligence Platform — Extraction Subsystem
Provides table extraction, comb-box character segmentation, OMR checkbox detection,
visual evidence cropping, and optional multimodal VLM adaptation.
"""

from extraction.models import (
    CheckboxState,
    CheckboxShape,
    EvidenceType,
    VLMProvider,
    TableCell,
    ExtractedTable,
    CombCell,
    ExtractedCombField,
    ExtractedCheckbox,
    VisualEvidenceItem,
    VLMStructuredResponse,
    StructuredPageExtractionResult,
)
from extraction.table_extractor import TableExtractor
from extraction.comb_segmenter import CombSegmenter
from extraction.omr_detector import OMRDetector
from extraction.visual_cropper import VisualCropper
from extraction.vlm_engine import VLMEngineAdapter

__all__ = [
    "CheckboxState",
    "CheckboxShape",
    "EvidenceType",
    "VLMProvider",
    "TableCell",
    "ExtractedTable",
    "CombCell",
    "ExtractedCombField",
    "ExtractedCheckbox",
    "VisualEvidenceItem",
    "VLMStructuredResponse",
    "StructuredPageExtractionResult",
    "TableExtractor",
    "CombSegmenter",
    "OMRDetector",
    "VisualCropper",
    "VLMEngineAdapter",
]
