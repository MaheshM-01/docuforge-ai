"""
Universal AI Document Intelligence Platform — Classification Subsystem
Exposes document and page models, rule-based classifier, ML classifier,
packet boundary detector, and master classification service.
"""

from classification.models import (
    DocumentClass,
    PageClass,
    ClassifierTier,
    ClassCandidate,
    PageClassificationResult,
    DocumentGroup,
    PacketSeparationResult,
    ClassificationResult,
)
from classification.rule_classifier import RuleBasedClassifier
from classification.ml_classifier import MachineLearningClassifier
from classification.packet_splitter import PacketSplitter
from classification.classifier_service import ClassificationService

__all__ = [
    "DocumentClass",
    "PageClass",
    "ClassifierTier",
    "ClassCandidate",
    "PageClassificationResult",
    "DocumentGroup",
    "PacketSeparationResult",
    "ClassificationResult",
    "RuleBasedClassifier",
    "MachineLearningClassifier",
    "PacketSplitter",
    "ClassificationService",
]
