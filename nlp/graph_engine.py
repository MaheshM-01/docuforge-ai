"""
Universal AI Document Intelligence Platform — Knowledge Graph Engine
Implements the core NetworkX MultiDiGraph knowledge graph builder:
  - Preserves parallel relationships between identical node pairs
  - Strict node and edge integrity validation (missing source/target detection)
  - Localized cycle validation (hierarchical relations only; zero global DAG constraint)
  - Coordinate provenance safeguards (UNTRANSFORMED_FALLBACK flagged unverified)
  - Tenant boundary enforcement (prevents cross-customer packet merging)
  - High-fidelity JSON serialization preserving Decimals, Enums, and dates without pickle
"""

import json
from datetime import datetime, date, timezone
from decimal import Decimal
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Set, Union
import networkx as nx

from nlp.entity_models import (
    EntityType,
    RelationType,
    SensitivityTier,
    CoordinateMappingStatus,
    Entity,
    EntityMention,
    EntityEvidence,
    EntityRelationship,
)
from extraction.models import VisualEvidenceItem, EvidenceType
from nlp.graph_models import (
    GraphNode,
    GraphEdge,
    GraphElementType,
    GraphValidationFinding,
    ValidationFindingSeverity,
    DocumentKnowledgeGraph,
)


CYCLE_RESTRICTED_RELATIONS: Set[str] = {
    RelationType.CONTAINS_LINE_ITEM.value,
}


class KnowledgeGraphBuilder:
    """
    Enterprise-grade NetworkX MultiDiGraph builder for document packets.
    Strictly preserves provenance, supports parallel edges, and safeguards coordinates.
    """

    def __init__(
        self,
        packet_id: str = "packet_default",
        tenant_id: Optional[str] = None,
        graph_id: Optional[str] = None,
    ):
        self.packet_id = packet_id
        self.tenant_id = tenant_id
        self.graph_id = graph_id or f"graph_{packet_id}_{int(datetime.now(timezone.utc).timestamp())}"
        
        # Underlying NetworkX Multi-Directed Graph
        self.nx_graph = nx.MultiDiGraph(
            graph_id=self.graph_id,
            packet_id=self.packet_id,
            tenant_id=self.tenant_id,
        )
        
        # Domain objects index
        self.nodes_dict: Dict[str, GraphNode] = {}
        self.edges_list: List[GraphEdge] = []
        self.edge_ids_set: Set[str] = set()
        self.validation_findings: List[GraphValidationFinding] = []
        self.rejected_edges: List[GraphEdge] = []
        self._finding_counter = 1

    def _record_finding(
        self,
        finding_type: str,
        severity: ValidationFindingSeverity,
        description: str,
        element_id: Optional[str] = None,
    ) -> GraphValidationFinding:
        """Internal helper to log and preserve graph validation findings."""
        f = GraphValidationFinding(
            finding_id=f"fnd_{self._finding_counter:04d}",
            finding_type=finding_type,
            severity=severity,
            description=description,
            element_id=element_id,
        )
        self._finding_counter += 1
        self.validation_findings.append(f)
        return f

    # ==========================================================================
    # 1. Node Registration & Coordinate Safeguards
    # ==========================================================================

    def add_node(self, node: GraphNode) -> Optional[GraphNode]:
        """
        Adds a pre-constructed GraphNode directly to the graph.
        Enforces tenant boundary isolation and deterministic duplicate ID handling:
          - Identical content: safe idempotent registration (no-op).
          - Conflicting content: rejected with 'duplicate_node_id' finding, preserving existing node.
        """
        if not node.node_id or not node.node_id.strip():
            raise ValueError("GraphNode must possess a non-empty stable node_id")

        # Tenant boundary check
        if self.tenant_id and node.tenant_id and (node.tenant_id != self.tenant_id):
            self._record_finding(
                finding_type="tenant_mismatch",
                severity=ValidationFindingSeverity.ERROR,
                description=f"Node {node.node_id} tenant '{node.tenant_id}' conflicts with graph tenant '{self.tenant_id}'",
                element_id=node.node_id,
            )
            raise ValueError(f"Tenant boundary violation: Node tenant '{node.tenant_id}' != Graph tenant '{self.tenant_id}'")

        # Duplicate node ID check
        if node.node_id in self.nodes_dict:
            existing = self.nodes_dict[node.node_id]
            is_identical = (
                existing.entity_type == node.entity_type
                and existing.canonical_value == node.canonical_value
                and existing.tenant_id == node.tenant_id
            )
            if is_identical:
                # Safe idempotent re-registration
                return existing

            # Conflicting duplicate: reject deterministically and preserve existing node
            self._record_finding(
                finding_type="duplicate_node_id",
                severity=ValidationFindingSeverity.WARNING,
                description=(
                    f"Duplicate node ID '{node.node_id}' rejected: incoming entity "
                    f"({node.entity_type}, '{node.canonical_value}') conflicts with existing "
                    f"({existing.entity_type}, '{existing.canonical_value}')"
                ),
                element_id=node.node_id,
            )
            return None

        # Register in NetworkX graph and dictionary
        self.nodes_dict[node.node_id] = node
        self.nx_graph.add_node(
            node.node_id,
            entity_type=node.entity_type,
            canonical_value=node.canonical_value,
            display_name=node.display_name,
            sensitivity_tier=node.sensitivity_tier.value,
            is_sensitive_pii=node.is_sensitive_pii,
            has_conflict=node.has_conflict,
            is_coordinate_verified=node.is_coordinate_verified,
            domain_object=node,
        )
        return node

    def add_entity_node(
        self,
        entity: Entity,
        tenant_id: Optional[str] = None,
    ) -> GraphNode:
        """
        Transforms a Phase 6 canonical Entity into a validated GraphNode.
        Evaluates coordinate provenance and verifies spatial authenticity.
        """
        # Coordinate verification analysis
        is_coord_verified = False
        coord_status = CoordinateMappingStatus.NOT_MAPPED
        primary_proc_box = None
        primary_orig_box = None
        
        source_doc_ids = set()
        page_numbers = set()
        mention_ids = []
        evidence_refs = []

        for m in entity.mentions:
            mention_ids.append(m.mention_id)
            ev = m.evidence
            if ev:
                source_doc_ids.add(ev.source_document_id)
                page_numbers.add(ev.page_number)
                if ev.table_cell_ref:
                    evidence_refs.append(f"table_cell_{ev.table_cell_ref}")
                if ev.comb_field_ref:
                    evidence_refs.append(f"comb_cell_{ev.comb_field_ref}")
                if ev.visual_evidence_ref:
                    evidence_refs.append(f"visual_{ev.visual_evidence_ref}")
                
                # Check mapping provenance
                if ev.coord_mapping_status in (CoordinateMappingStatus.EXACT_INVERTED, CoordinateMappingStatus.IDENTITY_PRISTINE):
                    is_coord_verified = True
                    coord_status = ev.coord_mapping_status
                    if primary_proc_box is None:
                        primary_proc_box = ev.bbox_processed
                        primary_orig_box = ev.bbox_original
                elif ev.coord_mapping_status == CoordinateMappingStatus.UNTRANSFORMED_FALLBACK:
                    if coord_status != CoordinateMappingStatus.EXACT_INVERTED:
                        coord_status = CoordinateMappingStatus.UNTRANSFORMED_FALLBACK
                    if primary_proc_box is None:
                        primary_proc_box = ev.bbox_processed
                        primary_orig_box = ev.bbox_original

        # Safeguard: Bbox equality is never treated as proof of validity
        if coord_status == CoordinateMappingStatus.UNTRANSFORMED_FALLBACK:
            is_coord_verified = False
            self._record_finding(
                finding_type="unverified_coordinates",
                severity=ValidationFindingSeverity.INFO,
                description=f"Entity {entity.entity_id} possesses unverified fallback coordinates (UNTRANSFORMED_FALLBACK)",
                element_id=entity.entity_id,
            )

        eff_tenant = tenant_id or self.tenant_id

        node = GraphNode(
            node_id=entity.entity_id,
            element_type=GraphElementType.CANONICAL_ENTITY,
            entity_type=entity.entity_type.value,
            canonical_value=entity.canonical_value,
            display_name=entity.display_name,
            sensitivity_tier=entity.sensitivity_tier,
            is_sensitive_pii=entity.is_sensitive_pii,
            source_mention_ids=mention_ids,
            source_document_ids=sorted(list(source_doc_ids)),
            page_provenance=sorted(list(page_numbers)),
            evidence_references=evidence_refs,
            bbox_processed=primary_proc_box,
            bbox_original=primary_orig_box,
            coordinate_mapping_status=coord_status,
            is_coordinate_verified=is_coord_verified,
            has_conflict=entity.has_conflict,
            conflicting_values=entity.conflicting_values,
            tenant_id=eff_tenant,
        )
        res = self.add_node(node)
        return res if res is not None else self.nodes_dict[node.node_id]

    def add_visual_proposal_node(
        self,
        item: VisualEvidenceItem,
        document_id: str,
        page_number: int = 1,
    ) -> GraphNode:
        """
        Registers a visual evidence proposal as a valid target GraphNode.
        Decoupled from authentication: strictly marked as VISUAL_PROPOSAL.
        """
        node_id = f"evidence_{item.evidence_id}"
        node = GraphNode(
            node_id=node_id,
            element_type=GraphElementType.VISUAL_PROPOSAL,
            entity_type=f"evidence_{item.evidence_type.value}",
            canonical_value=item.evidence_id,
            display_name=f"Visual Proposal ({item.evidence_type.value}: {item.color_family or 'standard'})",
            sensitivity_tier=SensitivityTier.INTERNAL_OPERATIONAL,
            is_sensitive_pii=False,
            source_document_ids=[document_id],
            page_provenance=[page_number],
            evidence_references=[item.evidence_id],
            bbox_processed=item.bbox_processed,
            bbox_original=item.bbox_original,
            coordinate_mapping_status=CoordinateMappingStatus.UNTRANSFORMED_FALLBACK,
            is_coordinate_verified=False,  # Phase 5C fallback policy: unverified
            tenant_id=self.tenant_id,
            metadata={
                "is_candidate_proposal": True,
                "confidence": item.confidence,
                "crop_path": str(item.crop_path) if item.crop_path else None,
            },
        )
        res = self.add_node(node)
        return res if res is not None else self.nodes_dict[node.node_id]

    # ==========================================================================
    # 2. Relationship Edge Registration & Localized Cycle Validation
    # ==========================================================================

    def add_relationship_edge(self, rel: EntityRelationship) -> Optional[GraphEdge]:
        """
        Registers a semantic directed relationship edge into the MultiDiGraph.
        Enforces source/target existence, duplicate edge-ID detection,
        and localized cycle prevention for hierarchical relationships.
        """
        src = rel.source_entity_id
        tgt = rel.target_entity_id
        rel_type_str = rel.relation_type.value if hasattr(rel.relation_type, "value") else str(rel.relation_type)

        # Integrity Check 1: Edge Source existence
        if src not in self.nodes_dict:
            self._record_finding(
                finding_type="missing_source",
                severity=ValidationFindingSeverity.ERROR,
                description=f"Relationship {rel.relationship_id} rejected: source node '{src}' does not exist",
                element_id=rel.relationship_id,
            )
            return None

        # Integrity Check 2: Edge Target existence
        if tgt not in self.nodes_dict:
            self._record_finding(
                finding_type="missing_target",
                severity=ValidationFindingSeverity.ERROR,
                description=f"Relationship {rel.relationship_id} rejected: target node '{tgt}' does not exist",
                element_id=rel.relationship_id,
            )
            return None

        # Integrity Check 3: Duplicate Relationship ID
        if rel.relationship_id in self.edge_ids_set:
            self._record_finding(
                finding_type="duplicate_edge_id",
                severity=ValidationFindingSeverity.WARNING,
                description=f"Duplicate relationship ID '{rel.relationship_id}' ignored",
                element_id=rel.relationship_id,
            )
            return None

        # Gather provenance from relationship evidence
        doc_ids = set()
        pages = set()
        ev_refs = []
        for ev in rel.evidence:
            doc_ids.add(ev.source_document_id)
            pages.add(ev.page_number)
            if ev.visual_evidence_ref:
                ev_refs.append(ev.visual_evidence_ref)

        is_proposal = rel_type_str in ("has_signature", "has_stamp", "has_photo")

        edge_obj = GraphEdge(
            edge_id=rel.relationship_id,
            source_id=src,
            target_id=tgt,
            relation_type=rel_type_str,
            confidence=rel.confidence,
            has_conflict=rel.has_conflict,
            evidence_references=ev_refs,
            source_document_ids=sorted(list(doc_ids)),
            page_provenance=sorted(list(pages)),
            is_visual_proposal=is_proposal,
        )

        # -------------------------------------------------------------
        # Integrity Check 4: Localized Cycle Prevention
        # Rule: No global DAG constraint! Only cycle-restricted relations checked.
        # -------------------------------------------------------------
        if rel_type_str in CYCLE_RESTRICTED_RELATIONS:
            # Check if adding (src -> tgt) creates a cycle in the sub-relation graph
            if self._creates_cycle_in_relation(src, tgt, rel_type_str):
                self._record_finding(
                    finding_type="rejected_cycle",
                    severity=ValidationFindingSeverity.WARNING,
                    description=f"Rejected relationship {rel.relationship_id}: creates cycle in hierarchical relation '{rel_type_str}' from {src} to {tgt}",
                    element_id=rel.relationship_id,
                )
                self.rejected_edges.append(edge_obj)
                return None

        # Register in NetworkX MultiDiGraph (supports multiple edges between same src and tgt)
        self.nx_graph.add_edge(
            src,
            tgt,
            key=rel.relationship_id,
            relation_type=rel_type_str,
            confidence=rel.confidence,
            has_conflict=rel.has_conflict,
            is_visual_proposal=is_proposal,
            domain_object=edge_obj,
        )
        self.edges_list.append(edge_obj)
        self.edge_ids_set.add(rel.relationship_id)
        return edge_obj

    def _creates_cycle_in_relation(self, source: str, target: str, rel_type: str) -> bool:
        """
        Evaluates whether adding edge (source -> target) of `rel_type` creates a cycle.
        True if a path already exists from `target` to `source` traversing only `rel_type` edges.
        """
        if source == target:
            return True

        # Build sub-view of edges matching rel_type
        matching_edges = [
            (u, v) for u, v, k, d in self.nx_graph.edges(data=True, keys=True)
            if d.get("relation_type") == rel_type
        ]
        sub = nx.DiGraph(matching_edges)
        if sub.has_node(target) and sub.has_node(source):
            return nx.has_path(sub, target, source)
        return False

    # ==========================================================================
    # 3. Serialization and Deserialization (Zero-Pickle Safe Engine)
    # ==========================================================================

    def to_document_knowledge_graph(self) -> DocumentKnowledgeGraph:
        """Assembles and returns a validated DocumentKnowledgeGraph schema."""
        return DocumentKnowledgeGraph(
            graph_id=self.graph_id,
            packet_id=self.packet_id,
            tenant_id=self.tenant_id,
            nodes=self.nodes_dict,
            edges=self.edges_list,
            validation_findings=self.validation_findings,
            rejected_edges=self.rejected_edges,
        )

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes graph to a pure Python dictionary.
        Encodes Decimal, datetime, and dates deterministically.
        """
        def _encode_val(v: Any) -> Any:
            if isinstance(v, Decimal):
                return {"__decimal__": str(v)}
            if isinstance(v, (datetime, date)):
                return {"__date__": v.isoformat()}
            if isinstance(v, Enum):
                return v.value
            if isinstance(v, dict):
                return {k: _encode_val(val) for k, val in v.items()}
            if isinstance(v, list):
                return [_encode_val(item) for item in v]
            return v

        return {
            "graph_id": self.graph_id,
            "packet_id": self.packet_id,
            "tenant_id": self.tenant_id,
            "nodes": {nid: _encode_val(node.model_dump()) for nid, node in self.nodes_dict.items()},
            "edges": [_encode_val(edge.model_dump()) for edge in self.edges_list],
            "validation_findings": [_encode_val(f.model_dump()) for f in self.validation_findings],
            "rejected_edges": [_encode_val(e.model_dump()) for e in self.rejected_edges],
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        """Serializes graph to safe, standard JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeGraphBuilder":
        """
        Reconstructs KnowledgeGraphBuilder from serialized dictionary.
        Decodes Decimals, dates, and reconstructs MultiDiGraph with integrity validation.
        """
        def _decode_val(v: Any) -> Any:
            if isinstance(v, dict):
                if "__decimal__" in v:
                    return Decimal(v["__decimal__"])
                if "__date__" in v:
                    try:
                        return datetime.fromisoformat(v["__date__"])
                    except ValueError:
                        return date.fromisoformat(v["__date__"])
                return {k: _decode_val(val) for k, val in v.items()}
            if isinstance(v, list):
                return [_decode_val(item) for item in v]
            return v

        builder = cls(
            packet_id=data.get("packet_id", "packet_default"),
            tenant_id=data.get("tenant_id"),
            graph_id=data.get("graph_id"),
        )

        # Restore nodes
        nodes_raw = data.get("nodes", {})
        for nid, n_data in nodes_raw.items():
            decoded = _decode_val(n_data)
            node = GraphNode(**decoded)
            builder.add_node(node)

        # Restore edges
        edges_raw = data.get("edges", [])
        for e_data in edges_raw:
            decoded = _decode_val(e_data)
            edge = GraphEdge(**decoded)
            # Add to MultiDiGraph and internal registries
            builder.nx_graph.add_edge(
                edge.source_id,
                edge.target_id,
                key=edge.edge_id,
                relation_type=edge.relation_type,
                confidence=edge.confidence,
                has_conflict=edge.has_conflict,
                is_visual_proposal=edge.is_visual_proposal,
                domain_object=edge,
            )
            builder.edges_list.append(edge)
            builder.edge_ids_set.add(edge.edge_id)

        # Restore findings & rejected
        findings_raw = data.get("validation_findings", [])
        for f_data in findings_raw:
            builder.validation_findings.append(GraphValidationFinding(**_decode_val(f_data)))

        rejected_raw = data.get("rejected_edges", [])
        for r_data in rejected_raw:
            builder.rejected_edges.append(GraphEdge(**_decode_val(r_data)))

        return builder

    @classmethod
    def from_json(cls, json_str: str) -> "KnowledgeGraphBuilder":
        """Reconstructs KnowledgeGraphBuilder from JSON string."""
        return cls.from_dict(json.loads(json_str))
