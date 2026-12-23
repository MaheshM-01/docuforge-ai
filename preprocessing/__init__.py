"""
Universal AI Document Intelligence Platform — Advanced Computer Vision Preprocessing Subsystem
Exposes multi-metric quality assessment, coordinate mapping traceability,
geometry rectification, adaptive enhancement, candidate optimization, and evaluation utilities.
"""

from preprocessing.models import (
    PreprocessingProfile,
    CandidateType,
    ImageColorMode,
    ExportFormat,
    DefectType,
    ImageQualityMetrics,
    TransformationRecord,
    CandidateResult,
    PreprocessedDocumentPage,
)
from preprocessing.coordinate_mapper import CoordinateMapper
from preprocessing.quality_analyzer import AdvancedQualityAnalyzer
from preprocessing.geometry import DocumentGeometryEngine
from preprocessing.adaptive_enhancer import AdaptiveEnhancer
from preprocessing.candidate_generator import CandidateGenerator
from preprocessing.preprocessor_service import AdvancedPreprocessingService
from preprocessing.evaluator import PreprocessingEvaluator

__all__ = [
    "PreprocessingProfile",
    "CandidateType",
    "ImageColorMode",
    "ExportFormat",
    "DefectType",
    "ImageQualityMetrics",
    "TransformationRecord",
    "CandidateResult",
    "PreprocessedDocumentPage",
    "CoordinateMapper",
    "AdvancedQualityAnalyzer",
    "DocumentGeometryEngine",
    "AdaptiveEnhancer",
    "CandidateGenerator",
    "AdvancedPreprocessingService",
    "PreprocessingEvaluator",
]
