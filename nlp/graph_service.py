"""
Universal AI Document Intelligence Platform — Master Knowledge Graph Orchestrator
Orchestrates Phase 6 entity deduplication, semantic relationships, and graph synthesis.
Guarantees:
  - Strict tenant boundary isolation (zero cross-tenant merging)
  - Explicit packet scoping without inferring identity from filenames
  - Node-edge integrity and automatic visual proposal node registration
  - Preserves provenance, coordinates, and conflict tracking across multi-page packets
"""

from typing import List, Dict, Any, Optional, Tuple, Set
from datetime import datetime, timezone

from nlp.entity_models import (
    EntityType,
    RelationType,
    Entity,
    EntityMention,
    EntityRelationship,
)
from nlp.entity_resolver import (
    EntityResolver,
    ResolutionResult,
)
from nlp.relationship_extractor import (
    SemanticRelationshipExtractor,
)
from extraction.models import VisualEvidenceItem
from nlp.graph_models import (
    GraphNode,
    GraphEdge,
    GraphElementType,
    DocumentKnowledgeGraph,
)
from nlp.graph_engine import (
    KnowledgeGraphBuilder,
)


class MasterKnowledgeGraphService:
    """
    Master Phase 6 Knowledge Graph and Cross-Page Synthesis Service.
    Transforms multi-page extraction and NLP results into validated knowledge graphs.
    """

    def __init__(
        self,
        resolver: Optional[EntityResolver] = None,
        rel_extractor: Optional[SemanticRelationshipExtractor] = None,
    ):
        self.resolver = resolver or EntityResolver()
        self.rel_extractor = rel_extractor or SemanticRelationshipExtractor()

    def build_graph_from_resolved_entities(
        self,
        resolved_entities: List[Entity],
        relationships: List[EntityRelationship],
        visual_evidence: Optional[List[VisualEvidenceItem]] = None,
        packet_id: str = "packet_default",
        tenant_id: Optional[str] = None,
    ) -> DocumentKnowledgeGraph:
        """
        Builds a validated DocumentKnowledgeGraph directly from pre-resolved entities.

        Args:
            resolved_entities: Canonical Entity instances from EntityResolver.
            relationships: Extracted EntityRelationship edges.
            visual_evidence: Optional Phase 5C visual evidence items (signatures, stamps, photos).
            packet_id: Explicit packet/batch identifier.
            tenant_id: Optional tenant isolation key.

        Returns:
            Validated DocumentKnowledgeGraph.
        """
        builder = KnowledgeGraphBuilder(packet_id=packet_id, tenant_id=tenant_id)

        # 1. Register canonical entity nodes
        for ent in resolved_entities:
            builder.add_entity_node(ent, tenant_id=tenant_id)

        # 2. Register visual evidence proposals as nodes to guarantee edge target existence
        if visual_evidence:
            for item in visual_evidence:
                builder.add_visual_proposal_node(item, document_id=packet_id, page_number=1)

        # 3. Register relationship edges
        for rel in relationships:
            builder.add_relationship_edge(rel)

        return builder.to_document_knowledge_graph()

    def synthesize_document_packet(
        self,
        mentions: List[EntityMention],
        visual_evidence: Optional[List[VisualEvidenceItem]] = None,
        packet_id: str = "packet_default",
        tenant_id: Optional[str] = None,
    ) -> DocumentKnowledgeGraph:
        """
        End-to-end Phase 6 synthesis pipeline:
          Mentions + Evidence -> Entity Resolution -> Relationship Extraction -> MultiDiGraph.

        Enforces tenant boundary isolation and preserves multi-page provenance.
        """
        if tenant_id:
            # Strict tenant boundary: Verify no mention asserts a contradictory tenant
            for m in mentions:
                m_tenant = getattr(m, "tenant_id", None)
                if m_tenant and m_tenant != tenant_id:
                    raise ValueError(
                        f"Tenant boundary violation: Mention '{m.mention_id}' tenant '{m_tenant}' conflicts with packet tenant '{tenant_id}'"
                    )

        # 1. Resolve mentions into canonical entities across pages
        resolution_result: ResolutionResult = self.resolver.resolve_mentions(
            mentions, document_id=packet_id
        )

        # 2. Extract semantic relationships across resolved entities
        relationships: List[EntityRelationship] = self.rel_extractor.extract_relationships(
            entities=resolution_result.entities,
            visual_evidence=visual_evidence,
            document_id=packet_id,
        )

        # 3. Construct knowledge graph
        return self.build_graph_from_resolved_entities(
            resolved_entities=resolution_result.entities,
            relationships=relationships,
            visual_evidence=visual_evidence,
            packet_id=packet_id,
            tenant_id=tenant_id,
        )
