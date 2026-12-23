"""
Universal AI Document Intelligence Platform — Knowledge Graph Domain Models
Defines Pydantic v2 schemas for:
  - Graph nodes representing canonical entities and visual layout proposals
  - Graph edges representing directed semantic and transactional relationships
  - Graph integrity findings, cycle validation records, and audit summaries
  - MultiDiGraph serialization contracts with Decimal and enum preservation
"""

from datetime import datetime, timezone, date
from decimal import Decimal
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Set
from pydantic import BaseModel, Field, ConfigDict, field_validator

from nlp.entity_models import (
    EntityType,
    RelationType,
    SensitivityTier,
    CoordinateMappingStatus,
    ValidationStatus,
    EntityEvidence,
    EntityMention,
    Entity,
    EntityRelationship,
    validate_optional_bbox,
)


class GraphElementType(str, Enum):
    """Categorization of nodes within the document knowledge graph."""
    CANONICAL_ENTITY = "canonical_entity"        # Standard business entity (Person, Org, Invoice, PAN)
    VISUAL_PROPOSAL = "visual_proposal"          # Evidence proposal (Signature, Stamp, Photo candidate)
    DOCUMENT_ROOT = "document_root"              # Document/Packet root node
    PAGE_ROOT = "page_root"                      # Page-level aggregation node


class ValidationFindingSeverity(str, Enum):
    """Severity classification for graph validation and integrity issues."""
    ERROR = "error"                              # Blocks edge/node registration or graph integrity
    WARNING = "warning"                          # Discrepancy or cycle prevented; execution continues
    INFO = "info"                                # Informational audit note (e.g. unverified coordinates)


class GraphValidationFinding(BaseModel):
    """Audit finding emitted when graph validation rules are evaluated."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    finding_id: str = Field(..., description="Unique finding identifier")
    finding_type: str = Field(..., description="'missing_source', 'missing_target', 'rejected_cycle', 'tenant_mismatch', 'unverified_coordinates'")
    severity: ValidationFindingSeverity = Field(default=ValidationFindingSeverity.WARNING)
    description: str = Field(..., description="Human-readable explanation of the finding")
    element_id: Optional[str] = Field(default=None, description="Affected node or edge identifier")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class GraphNode(BaseModel):
    """
    Knowledge graph node representing an entity, visual proposal, or document node.
    Preserves full provenance, sensitivity, coordinates, and conflict tracking.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    node_id: str = Field(..., description="Stable canonical entity ID (e.g. ent_pan_001, doc_root_01)")
    element_type: GraphElementType = Field(default=GraphElementType.CANONICAL_ENTITY)
    entity_type: str = Field(..., description="EntityType name or custom element label")
    canonical_value: Any = Field(..., description="Resolved value (string, Decimal, date, etc.)")
    display_name: str = Field(..., description="Human-readable label for reporting and visualization")
    sensitivity_tier: SensitivityTier = Field(default=SensitivityTier.INTERNAL_OPERATIONAL)
    is_sensitive_pii: bool = Field(default=False)
    
    # Provenance tracking
    source_mention_ids: List[str] = Field(default_factory=list)
    source_document_ids: List[str] = Field(default_factory=list)
    page_provenance: List[int] = Field(default_factory=list)
    evidence_references: List[str] = Field(default_factory=list)
    
    # Coordinate safeguards
    bbox_processed: Optional[Tuple[float, float, float, float]] = None
    bbox_original: Optional[Tuple[float, float, float, float]] = None
    coordinate_mapping_status: CoordinateMappingStatus = Field(default=CoordinateMappingStatus.NOT_MAPPED)
    is_coordinate_verified: bool = Field(default=False, description="True only if EXACT_INVERTED or IDENTITY_PRISTINE")
    
    # Conflict preservation
    has_conflict: bool = Field(default=False)
    conflicting_values: List[Any] = Field(default_factory=list)
    
    # Tenant / Boundary context
    tenant_id: Optional[str] = Field(default=None, description="Explicit tenant identifier for boundary isolation")
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("bbox_processed", "bbox_original")
    @classmethod
    def check_bbox(cls, v: Optional[Tuple[float, float, float, float]]) -> Optional[Tuple[float, float, float, float]]:
        return validate_optional_bbox(v)


class GraphEdge(BaseModel):
    """
    Directed semantic edge connecting two GraphNodes in the MultiDiGraph.
    Preserves relationship type, confidence, evidence, and conflict status.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    edge_id: str = Field(..., description="Stable relationship identifier (e.g. rel_0001)")
    source_id: str = Field(..., description="Source node ID")
    target_id: str = Field(..., description="Target node ID")
    relation_type: str = Field(..., description="RelationType value (e.g. billed_to, has_identifier)")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    
    # Provenance & Evidence
    evidence_references: List[str] = Field(default_factory=list)
    source_document_ids: List[str] = Field(default_factory=list)
    page_provenance: List[int] = Field(default_factory=list)
    
    # Semantics & Conflict
    is_visual_proposal: bool = Field(default=False, description="True if evidence proposal; never implies authentication")
    has_conflict: bool = Field(default=False, description="True if competing targets exist for 1:1 relationship")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentKnowledgeGraph(BaseModel):
    """
    Master container for an extracted and synthesized document knowledge graph.
    Provides structured node/edge storage, validation findings, and audit metadata.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    graph_id: str = Field(..., description="Unique graph instance identifier")
    packet_id: str = Field(..., description="Target document or packet boundary identifier")
    tenant_id: Optional[str] = Field(default=None, description="Tenant scope if multi-tenant")
    nodes: Dict[str, GraphNode] = Field(default_factory=dict, description="Map of node_id -> GraphNode")
    edges: List[GraphEdge] = Field(default_factory=list, description="All directed edges")
    validation_findings: List[GraphValidationFinding] = Field(default_factory=list)
    rejected_edges: List[GraphEdge] = Field(default_factory=list, description="Edges rejected by cycle or integrity rules")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    @property
    def document_ids(self) -> List[str]:
        doc_set = set()
        for n in self.nodes.values():
            doc_set.update(n.source_document_ids)
        return sorted(list(doc_set))
