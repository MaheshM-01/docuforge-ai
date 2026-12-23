"""
Universal AI Document Intelligence Platform — Natural Language Processing & Information Extraction
Exposes core entity domain models, high-precision rule-based NER, checksum algorithms,
spatial key-value association extractors, advanced date/monetary normalizers,
conservative entity resolvers, semantic relationship extractors,
and the NetworkX MultiDiGraph knowledge graph engine.
"""

from nlp.entity_models import (
    EntityType,
    SensitivityTier,
    CoordinateMappingStatus,
    ValidationStatus,
    RelationType,
    EntityConfidence,
    EntityEvidence,
    EntityMention,
    Entity,
    EntityRelationship,
    ExtractedDocumentEntities,
    ENTITY_SENSITIVITY_MAP,
    mask_sensitive_value,
)
from nlp.ner_engine import (
    BaseNEREngine,
    RuleAndPatternNEREngine,
    validate_verhoeff,
    generate_verhoeff_check_digit,
    validate_gstin_mod36,
    calculate_gstin_check_digit,
    DEFAULT_GSTIN_STATE_REGISTRY,
    PAN_ENTITY_CATEGORIES,
    MULTILINGUAL_LABEL_ANCHORS,
)
from nlp.key_value_extractor import (
    SpatialKeyValueExtractor,
    SpatialCandidate,
)
from nlp.normalization import (
    NormalizationStatus,
    DateFormatPreference,
    DateNormalizationResult,
    MonetaryNormalizationResult,
    NumericNormalizationResult,
    DateNormalizer,
    MonetaryNormalizer,
    normalize_date,
    normalize_monetary,
)
from nlp.entity_resolver import (
    ResolutionStrategy,
    ResolutionDecision,
    EntityConflictRecord,
    ResolutionResult,
    EntityResolver,
)
from nlp.relationship_extractor import (
    SemanticRelationshipExtractor,
)
from nlp.graph_models import (
    GraphElementType,
    ValidationFindingSeverity,
    GraphValidationFinding,
    GraphNode,
    GraphEdge,
    DocumentKnowledgeGraph,
)
from nlp.graph_engine import (
    KnowledgeGraphBuilder,
    CYCLE_RESTRICTED_RELATIONS,
)
from nlp.graph_service import (
    MasterKnowledgeGraphService,
)
from nlp.packet_intelligence import (
    DocumentRelationshipType,
    ThreeWayMatchStatus,
    DocumentDescriptor,
    PacketPathStep,
    PacketPath,
    PacketSynthesisReport,
    PacketIntelligenceEngine,
)

__all__ = [
    # Domain Models & Enums (Phase 6B)
    "EntityType",
    "SensitivityTier",
    "CoordinateMappingStatus",
    "ValidationStatus",
    "RelationType",
    "EntityConfidence",
    "EntityEvidence",
    "EntityMention",
    "Entity",
    "EntityRelationship",
    "ExtractedDocumentEntities",
    "ENTITY_SENSITIVITY_MAP",
    "mask_sensitive_value",
    # Rule NER & Checksums (Phase 6B)
    "BaseNEREngine",
    "RuleAndPatternNEREngine",
    "validate_verhoeff",
    "generate_verhoeff_check_digit",
    "validate_gstin_mod36",
    "calculate_gstin_check_digit",
    "DEFAULT_GSTIN_STATE_REGISTRY",
    "PAN_ENTITY_CATEGORIES",
    "MULTILINGUAL_LABEL_ANCHORS",
    # Spatial K-V Extractor (Phase 6B)
    "SpatialKeyValueExtractor",
    "SpatialCandidate",
    # Normalization (Phase 6C)
    "NormalizationStatus",
    "DateFormatPreference",
    "DateNormalizationResult",
    "MonetaryNormalizationResult",
    "NumericNormalizationResult",
    "DateNormalizer",
    "MonetaryNormalizer",
    "normalize_date",
    "normalize_monetary",
    # Entity Resolution (Phase 6C)
    "ResolutionStrategy",
    "ResolutionDecision",
    "EntityConflictRecord",
    "ResolutionResult",
    "EntityResolver",
    # Semantic Relationships (Phase 6C)
    "SemanticRelationshipExtractor",
    # Knowledge Graph Engine (Phase 6D)
    "GraphElementType",
    "ValidationFindingSeverity",
    "GraphValidationFinding",
    "GraphNode",
    "GraphEdge",
    "DocumentKnowledgeGraph",
    "KnowledgeGraphBuilder",
    "CYCLE_RESTRICTED_RELATIONS",
    "MasterKnowledgeGraphService",
    # Packet Intelligence (Phase 9)
    "DocumentRelationshipType",
    "ThreeWayMatchStatus",
    "DocumentDescriptor",
    "PacketPathStep",
    "PacketPath",
    "PacketSynthesisReport",
    "PacketIntelligenceEngine",
]
