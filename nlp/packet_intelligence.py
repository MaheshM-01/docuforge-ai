"""
Universal AI Document Intelligence Platform — Multi-Document Packet Intelligence & Graph Traversal
Phase 9 Implementation:
  - Multi-document packet understanding (Invoice <-> PO <-> Delivery Receipt <-> Contract <-> ID)
  - Document-level roots and semantic document relationships
  - Cross-document entity linkage and shared identifier discovery
  - Semantic path finding, neighborhood extraction, and graph querying
  - Packet synthesis reporting with 3-way match evaluation and discrepancy detection
"""

from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Set
import networkx as nx
from pydantic import BaseModel, Field, ConfigDict

from nlp.entity_models import (
    EntityType,
    RelationType,
    SensitivityTier,
    CoordinateMappingStatus,
    Entity,
    EntityRelationship,
    mask_sensitive_value,
)
from nlp.graph_models import (
    GraphNode,
    GraphEdge,
    GraphElementType,
    DocumentKnowledgeGraph,
    ValidationFindingSeverity,
)
from nlp.graph_engine import KnowledgeGraphBuilder


class DocumentRelationshipType(str, Enum):
    """Semantic relationships between documents in a multi-document packet."""
    REFERENCES_PO = "references_po"              # Invoice -> Purchase Order
    FULFILLS_PO = "fulfills_po"                  # Delivery Receipt / Shipment -> Purchase Order
    MATCHES_RECEIPT = "matches_receipt"          # Invoice -> Delivery Receipt
    GOVERNED_BY_CONTRACT = "governed_by_contract"  # Invoice / PO -> Master Agreement / Contract
    SUPPORTS_IDENTITY = "supports_identity"      # Form / Claim -> KYC Identity Document (PAN / Aadhaar)
    CONTAINS_ENTITY = "contains_entity"          # Document Root -> Entity
    SHARED_IDENTIFIER = "shared_identifier"      # Entity -> Shared across multiple documents


class ThreeWayMatchStatus(str, Enum):
    """Three-way match synthesis status for commercial packets."""
    COMPLETE_MATCH = "complete_match"            # Invoice, PO, and Receipt all present and linked
    MISSING_PO = "missing_po"                    # Invoice and Receipt present, but PO missing
    MISSING_RECEIPT = "missing_receipt"          # Invoice and PO present, but Receipt missing
    ONLY_INVOICE = "only_invoice"                # Invoice alone, no PO or Receipt
    NO_COMMERCIAL_DOCS = "no_commercial_docs"    # Non-invoice packet (e.g. KYC, forms only)
    DISCREPANCY_DETECTED = "discrepancy_detected"# Documents linked but monetary/item discrepancies found


class DocumentDescriptor(BaseModel):
    """Metadata descriptor for a document within a multi-document packet."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str = Field(..., description="Unique document ID (e.g. doc_inv_001)")
    document_type: str = Field(..., description="'invoice', 'purchase_order', 'delivery_receipt', 'contract', 'pan_card', 'aadhaar_card', 'bank_statement'")
    title: Optional[str] = Field(default=None)
    page_count: int = Field(default=1, ge=1)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class PacketPathStep(BaseModel):
    """A single step along a semantic path in the knowledge graph."""
    node_id: str
    element_type: str
    display_name: str
    edge_relation: Optional[str] = None


class PacketPath(BaseModel):
    """A resolved path connecting two nodes in the knowledge graph."""
    source_id: str
    target_id: str
    path_length: int
    steps: List[PacketPathStep]
    relations: List[str]


class PacketSynthesisReport(BaseModel):
    """
    Comprehensive synthesis report for a multi-document packet.
    Summarizes document types, cross-document links, shared entities, 3-way match, and discrepancies.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    packet_id: str
    tenant_id: Optional[str] = None
    document_count: int
    document_types: List[str]
    total_entity_count: int
    shared_entities: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Map of entity_id -> list of document_ids where the entity appears"
    )
    cross_document_links: List[Dict[str, Any]] = Field(default_factory=list)
    three_way_match_status: ThreeWayMatchStatus = Field(default=ThreeWayMatchStatus.NO_COMMERCIAL_DOCS)
    discrepancies: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class PacketIntelligenceEngine:
    """
    Engine for multi-document packet intelligence, semantic graph traversal, and packet synthesis.
    Works natively on KnowledgeGraphBuilder and NetworkX MultiDiGraph instances.
    """

    def __init__(self):
        pass

    def register_document(
        self,
        builder: KnowledgeGraphBuilder,
        doc: DocumentDescriptor,
    ) -> GraphNode:
        """
        Registers a document root node in the knowledge graph.
        """
        node_id = f"doc_{doc.document_id}" if not doc.document_id.startswith("doc_") else doc.document_id
        doc_node = GraphNode(
            node_id=node_id,
            element_type=GraphElementType.DOCUMENT_ROOT,
            entity_type=doc.document_type,
            canonical_value=doc.document_id,
            display_name=doc.title or f"Document: {doc.document_type} ({doc.document_id})",
            sensitivity_tier=SensitivityTier.INTERNAL_OPERATIONAL,
            is_sensitive_pii=False,
            source_document_ids=[doc.document_id],
            page_provenance=list(range(1, doc.page_count + 1)),
            metadata={
                "document_type": doc.document_type,
                "page_count": doc.page_count,
                **doc.metadata,
            },
        )
        builder.add_node(doc_node)
        return doc_node

    def link_document_to_entity(
        self,
        builder: KnowledgeGraphBuilder,
        document_id: str,
        entity_id: str,
    ) -> Optional[GraphEdge]:
        """
        Adds a CONTAINS_ENTITY edge from document root node to an entity node.
        """
        doc_node_id = f"doc_{document_id}" if not document_id.startswith("doc_") else document_id
        if doc_node_id not in builder.nodes_dict or entity_id not in builder.nodes_dict:
            return None

        edge_id = f"rel_doc_ent_{doc_node_id}_{entity_id}"
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=doc_node_id,
            target_id=entity_id,
            relation_type=DocumentRelationshipType.CONTAINS_ENTITY.value,
            confidence=1.0,
            source_document_ids=[document_id],
        )
        builder.nx_graph.add_edge(
            doc_node_id,
            entity_id,
            key=edge_id,
            relation_type=DocumentRelationshipType.CONTAINS_ENTITY.value,
            confidence=1.0,
            domain_object=edge,
        )
        builder.edges_list.append(edge)
        builder.edge_ids_set.add(edge_id)
        return edge

    def link_documents(
        self,
        builder: KnowledgeGraphBuilder,
        source_doc_id: str,
        target_doc_id: str,
        relation_type: str,
        confidence: float = 1.0,
        evidence_references: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[GraphEdge]:
        """
        Adds a directed semantic edge between two document roots in the packet.
        """
        src_node_id = f"doc_{source_doc_id}" if not source_doc_id.startswith("doc_") else source_doc_id
        tgt_node_id = f"doc_{target_doc_id}" if not target_doc_id.startswith("doc_") else target_doc_id

        if src_node_id not in builder.nodes_dict or tgt_node_id not in builder.nodes_dict:
            return None

        edge_id = f"rel_doc_doc_{src_node_id}_{tgt_node_id}_{relation_type}"
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=src_node_id,
            target_id=tgt_node_id,
            relation_type=relation_type,
            confidence=confidence,
            evidence_references=evidence_references or [],
            source_document_ids=[source_doc_id, target_doc_id],
            metadata=metadata or {},
        )
        builder.nx_graph.add_edge(
            src_node_id,
            tgt_node_id,
            key=edge_id,
            relation_type=relation_type,
            confidence=confidence,
            domain_object=edge,
        )
        builder.edges_list.append(edge)
        builder.edge_ids_set.add(edge_id)
        return edge

    def infer_packet_relationships(
        self,
        builder: KnowledgeGraphBuilder,
    ) -> List[GraphEdge]:
        """
        Automatically analyzes registered nodes to infer cross-document relationships:
        1. Document roots referencing Purchase Order numbers matching other document roots or entities.
        2. Delivery Receipts matching Invoices or POs.
        3. Contracts governing Invoices/POs.
        4. Shared canonical entities linking documents.
        """
        new_edges: List[GraphEdge] = []
        doc_nodes = [
            n for n in builder.nodes_dict.values()
            if n.element_type == GraphElementType.DOCUMENT_ROOT
        ]

        # Map document types
        docs_by_type: Dict[str, List[GraphNode]] = {}
        for d in doc_nodes:
            doc_type = d.entity_type.lower()
            docs_by_type.setdefault(doc_type, []).append(d)

        invoices = docs_by_type.get("invoice", [])
        pos = docs_by_type.get("purchase_order", [])
        receipts = docs_by_type.get("delivery_receipt", []) + docs_by_type.get("receipt", [])
        contracts = docs_by_type.get("contract", []) + docs_by_type.get("agreement", [])

        # 1. Match Invoices to POs
        for inv in invoices:
            # Check entities connected to this invoice
            inv_po_numbers = set()
            inv_id = inv.source_document_ids[0] if inv.source_document_ids else inv.canonical_value
            for node in builder.nodes_dict.values():
                if node.entity_type == EntityType.PURCHASE_ORDER_NUMBER.value and inv_id in node.source_document_ids:
                    inv_po_numbers.add(str(node.canonical_value).strip().upper())

            for po in pos:
                po_id = po.source_document_ids[0] if po.source_document_ids else po.canonical_value
                po_number = po.metadata.get("po_number")
                po_numbers = {str(po_id).strip().upper()}
                if po_number:
                    po_numbers.add(str(po_number).strip().upper())
                
                # Check PO entities
                for node in builder.nodes_dict.values():
                    if node.entity_type == EntityType.PURCHASE_ORDER_NUMBER.value and po_id in node.source_document_ids:
                        po_numbers.add(str(node.canonical_value).strip().upper())

                if inv_po_numbers.intersection(po_numbers):
                    edge = self.link_documents(
                        builder,
                        source_doc_id=inv.node_id,
                        target_doc_id=po.node_id,
                        relation_type=DocumentRelationshipType.REFERENCES_PO.value,
                        confidence=0.95,
                    )
                    if edge:
                        new_edges.append(edge)

        # 2. Match Receipts to Invoices or POs
        for rcpt in receipts:
            rcpt_id = rcpt.source_document_ids[0] if rcpt.source_document_ids else rcpt.canonical_value
            rcpt_refs = set()
            for node in builder.nodes_dict.values():
                if node.entity_type in (EntityType.PURCHASE_ORDER_NUMBER.value, EntityType.INVOICE_NUMBER.value) and rcpt_id in node.source_document_ids:
                    rcpt_refs.add(str(node.canonical_value).strip().upper())

            # Match to PO
            for po in pos:
                po_id = po.source_document_ids[0] if po.source_document_ids else po.canonical_value
                po_num = str(po.metadata.get("po_number", po_id)).strip().upper()
                if po_num in rcpt_refs:
                    edge = self.link_documents(
                        builder,
                        source_doc_id=rcpt.node_id,
                        target_doc_id=po.node_id,
                        relation_type=DocumentRelationshipType.FULFILLS_PO.value,
                        confidence=0.92,
                    )
                    if edge:
                        new_edges.append(edge)

            # Match to Invoice
            for inv in invoices:
                inv_id = inv.source_document_ids[0] if inv.source_document_ids else inv.canonical_value
                inv_num = str(inv.metadata.get("invoice_number", inv_id)).strip().upper()
                if inv_num in rcpt_refs:
                    edge = self.link_documents(
                        builder,
                        source_doc_id=inv.node_id,
                        target_doc_id=rcpt.node_id,
                        relation_type=DocumentRelationshipType.MATCHES_RECEIPT.value,
                        confidence=0.92,
                    )
                    if edge:
                        new_edges.append(edge)

        # 3. Match Contracts to Invoices/POs
        for contract in contracts:
            contract_vendor = contract.metadata.get("vendor_name", "").strip().lower()
            for inv in invoices:
                inv_vendor = inv.metadata.get("vendor_name", "").strip().lower()
                if contract_vendor and inv_vendor and contract_vendor == inv_vendor:
                    edge = self.link_documents(
                        builder,
                        source_doc_id=inv.node_id,
                        target_doc_id=contract.node_id,
                        relation_type=DocumentRelationshipType.GOVERNED_BY_CONTRACT.value,
                        confidence=0.88,
                    )
                    if edge:
                        new_edges.append(edge)

        return new_edges

    def query_entities(
        self,
        builder: KnowledgeGraphBuilder,
        entity_type: Optional[str] = None,
        search_value: Optional[str] = None,
        document_id: Optional[str] = None,
    ) -> List[GraphNode]:
        """
        Fast filtered query across all nodes in the knowledge graph.
        """
        results: List[GraphNode] = []
        search_lower = search_value.lower() if search_value else None

        for node in builder.nodes_dict.values():
            if entity_type and node.entity_type != entity_type:
                continue
            if document_id and document_id not in node.source_document_ids:
                continue
            if search_lower:
                val_str = str(node.canonical_value).lower()
                disp_str = node.display_name.lower()
                if search_lower not in val_str and search_lower not in disp_str:
                    continue
            results.append(node)

        return results

    def find_path(
        self,
        builder: KnowledgeGraphBuilder,
        source_id: str,
        target_id: str,
        max_depth: int = 5,
    ) -> Optional[PacketPath]:
        """
        Finds the shortest directed path between two nodes in the knowledge graph.
        Falls back to undirected traversal if directed path does not exist.
        """
        if source_id not in builder.nx_graph or target_id not in builder.nx_graph:
            return None

        # 1. Try directed shortest path
        path_nodes: Optional[List[str]] = None
        if nx.has_path(builder.nx_graph, source_id, target_id):
            try:
                path_nodes = nx.shortest_path(builder.nx_graph, source=source_id, target=target_id)
            except nx.NetworkXNoPath:
                path_nodes = None

        # 2. Try undirected path if directed path not found
        if not path_nodes:
            undirected = builder.nx_graph.to_undirected()
            if nx.has_path(undirected, source_id, target_id):
                try:
                    path_nodes = nx.shortest_path(undirected, source=source_id, target=target_id)
                except nx.NetworkXNoPath:
                    path_nodes = None

        if not path_nodes or len(path_nodes) > max_depth + 1:
            return None

        steps: List[PacketPathStep] = []
        relations: List[str] = []

        for i, nid in enumerate(path_nodes):
            node_obj = builder.nodes_dict.get(nid)
            elem_type = node_obj.element_type.value if node_obj else "unknown"
            disp_name = node_obj.display_name if node_obj else nid

            edge_rel = None
            if i < len(path_nodes) - 1:
                next_nid = path_nodes[i + 1]
                # Look for edge between nid and next_nid (or next_nid and nid)
                edge_data = builder.nx_graph.get_edge_data(nid, next_nid)
                if not edge_data:
                    edge_data = builder.nx_graph.get_edge_data(next_nid, nid)
                if edge_data:
                    # MultiDiGraph returns a dict of keys -> attrs
                    first_key = next(iter(edge_data))
                    edge_rel = edge_data[first_key].get("relation_type", "connected")
                relations.append(edge_rel or "connected")

            steps.append(
                PacketPathStep(
                    node_id=nid,
                    element_type=elem_type,
                    display_name=disp_name,
                    edge_relation=edge_rel,
                )
            )

        return PacketPath(
            source_id=source_id,
            target_id=target_id,
            path_length=len(path_nodes) - 1,
            steps=steps,
            relations=relations,
        )

    def get_entity_neighborhood(
        self,
        builder: KnowledgeGraphBuilder,
        entity_id: str,
        hops: int = 1,
    ) -> Dict[str, Any]:
        """
        Extracts the k-hop ego network around an entity.
        Returns nodes and edges within the specified radius.
        """
        if entity_id not in builder.nx_graph:
            return {"nodes": [], "edges": []}

        subgraph_nodes = {entity_id}
        current_layer = {entity_id}

        for _ in range(hops):
            next_layer = set()
            for n in current_layer:
                # Add successors and predecessors (in-edges and out-edges)
                next_layer.update(builder.nx_graph.successors(n))
                next_layer.update(builder.nx_graph.predecessors(n))
            subgraph_nodes.update(next_layer)
            current_layer = next_layer

        nodes_out = [
            builder.nodes_dict[nid] for nid in subgraph_nodes if nid in builder.nodes_dict
        ]
        edges_out = [
            e for e in builder.edges_list
            if e.source_id in subgraph_nodes and e.target_id in subgraph_nodes
        ]

        return {
            "center_id": entity_id,
            "hops": hops,
            "nodes": [n.model_dump() for n in nodes_out],
            "edges": [e.model_dump() for e in edges_out],
        }

    def synthesize_packet(
        self,
        builder: KnowledgeGraphBuilder,
        packet_id: Optional[str] = None,
    ) -> PacketSynthesisReport:
        """
        Performs comprehensive multi-document packet synthesis:
        - Catalogs all document roots
        - Discovers shared entities across documents
        - Evaluates 3-way match status (Invoice vs PO vs Receipt)
        - Detects cross-document discrepancies
        """
        pid = packet_id or builder.packet_id
        doc_nodes = [
            n for n in builder.nodes_dict.values()
            if n.element_type == GraphElementType.DOCUMENT_ROOT
        ]
        doc_types = [d.entity_type for d in doc_nodes]

        # 1. Map shared entities (appearing in >1 document)
        entity_doc_map: Dict[str, Set[str]] = {}
        for nid, node in builder.nodes_dict.items():
            if node.element_type == GraphElementType.DOCUMENT_ROOT:
                continue
            for doc_id in node.source_document_ids:
                entity_doc_map.setdefault(nid, set()).add(doc_id)

        shared_entities = {
            nid: sorted(list(docs))
            for nid, docs in entity_doc_map.items()
            if len(docs) > 1
        }

        # 2. Extract cross-document links
        cross_doc_links: List[Dict[str, Any]] = []
        for e in builder.edges_list:
            src_node = builder.nodes_dict.get(e.source_id)
            tgt_node = builder.nodes_dict.get(e.target_id)
            if src_node and tgt_node and (
                src_node.element_type == GraphElementType.DOCUMENT_ROOT
                and tgt_node.element_type == GraphElementType.DOCUMENT_ROOT
            ):
                cross_doc_links.append({
                    "edge_id": e.edge_id,
                    "source_doc": src_node.canonical_value,
                    "target_doc": tgt_node.canonical_value,
                    "relation_type": e.relation_type,
                    "confidence": e.confidence,
                })

        # 3. Determine Three-Way Match Status
        has_invoice = any("invoice" in dt.lower() for dt in doc_types)
        has_po = any("purchase_order" in dt.lower() or "po" in dt.lower() for dt in doc_types)
        has_receipt = any("receipt" in dt.lower() or "delivery" in dt.lower() for dt in doc_types)

        discrepancies: List[str] = []

        if has_invoice and has_po and has_receipt:
            # Check if links exist
            has_po_link = any(l["relation_type"] == DocumentRelationshipType.REFERENCES_PO.value for l in cross_doc_links)
            has_rcpt_link = any(
                l["relation_type"] in (DocumentRelationshipType.MATCHES_RECEIPT.value, DocumentRelationshipType.FULFILLS_PO.value)
                for l in cross_doc_links
            )
            if has_po_link and has_rcpt_link:
                three_way_status = ThreeWayMatchStatus.COMPLETE_MATCH
            else:
                three_way_status = ThreeWayMatchStatus.DISCREPANCY_DETECTED
                if not has_po_link:
                    discrepancies.append("Invoice does not link to Purchase Order")
                if not has_rcpt_link:
                    discrepancies.append("Receipt does not link to Invoice or Purchase Order")
        elif has_invoice and has_po and not has_receipt:
            three_way_status = ThreeWayMatchStatus.MISSING_RECEIPT
            discrepancies.append("Missing Delivery Receipt for complete 3-way commercial match")
        elif has_invoice and not has_po and has_receipt:
            three_way_status = ThreeWayMatchStatus.MISSING_PO
            discrepancies.append("Missing Purchase Order for complete 3-way commercial match")
        elif has_invoice and not has_po and not has_receipt:
            three_way_status = ThreeWayMatchStatus.ONLY_INVOICE
        else:
            three_way_status = ThreeWayMatchStatus.NO_COMMERCIAL_DOCS

        # Check for conflicting entities
        conflicting_nodes = [
            n for n in builder.nodes_dict.values()
            if getattr(n, "has_conflict", False)
        ]
        for cn in conflicting_nodes:
            discrepancies.append(
                f"Conflicting values detected for entity '{cn.display_name}' ({cn.entity_type})"
            )

        return PacketSynthesisReport(
            packet_id=pid,
            tenant_id=builder.tenant_id,
            document_count=len(doc_nodes),
            document_types=sorted(list(set(doc_types))),
            total_entity_count=len(builder.nodes_dict),
            shared_entities=shared_entities,
            cross_document_links=cross_doc_links,
            three_way_match_status=three_way_status,
            discrepancies=discrepancies,
        )
