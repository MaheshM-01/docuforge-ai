"""
Unit & Integration Tests for Phase 9: Advanced Document Intelligence & Knowledge Graph Integration
Verifies:
  - Document descriptor and document root registration
  - Document-to-entity containment links
  - Cross-document relationship linking (Invoice <-> PO <-> Receipt <-> Contract)
  - Automated inference of cross-document relationships based on PO/Invoice numbers and vendors
  - Knowledge graph querying and filtering
  - Semantic path traversal across entities and document roots
  - Entity k-hop neighborhood extraction
  - Comprehensive packet synthesis report and 3-way match classification
"""

import pytest
from decimal import Decimal
from datetime import date

from nlp.entity_models import (
    EntityType,
    RelationType,
    Entity,
    EntityMention,
    CoordinateMappingStatus,
    SensitivityTier,
)
from nlp.graph_models import (
    GraphNode,
    GraphEdge,
    GraphElementType,
    DocumentKnowledgeGraph,
)
from nlp.graph_engine import KnowledgeGraphBuilder
from nlp.packet_intelligence import (
    DocumentRelationshipType,
    ThreeWayMatchStatus,
    DocumentDescriptor,
    PacketPathStep,
    PacketPath,
    PacketSynthesisReport,
    PacketIntelligenceEngine,
)


@pytest.fixture
def graph_builder():
    return KnowledgeGraphBuilder(packet_id="packet_commercial_001")


@pytest.fixture
def intelligence_engine():
    return PacketIntelligenceEngine()


def test_document_descriptor_registration(graph_builder, intelligence_engine):
    """Verifies registering a document descriptor creates a valid DOCUMENT_ROOT node."""
    doc = DocumentDescriptor(
        document_id="inv_9001",
        document_type="invoice",
        title="Tax Invoice #9001",
        page_count=2,
        metadata={"vendor_name": "Acme Industrial", "po_number": "PO-5544"},
    )
    doc_node = intelligence_engine.register_document(graph_builder, doc)
    
    assert doc_node.node_id == "doc_inv_9001"
    assert doc_node.element_type == GraphElementType.DOCUMENT_ROOT
    assert doc_node.entity_type == "invoice"
    assert doc_node.metadata["page_count"] == 2
    assert "doc_inv_9001" in graph_builder.nodes_dict
    assert "doc_inv_9001" in graph_builder.nx_graph


def test_link_document_to_entity(graph_builder, intelligence_engine):
    """Verifies adding a CONTAINS_ENTITY edge from document root to an entity."""
    doc = DocumentDescriptor(document_id="inv_01", document_type="invoice")
    intelligence_engine.register_document(graph_builder, doc)

    # Add entity node
    ent = GraphNode(
        node_id="ent_total_01",
        element_type=GraphElementType.CANONICAL_ENTITY,
        entity_type=EntityType.TOTAL_AMOUNT.value,
        canonical_value=Decimal("15000.00"),
        display_name="Total: ₹15,000.00",
        source_document_ids=["inv_01"],
    )
    graph_builder.add_node(ent)

    edge = intelligence_engine.link_document_to_entity(
        graph_builder,
        document_id="inv_01",
        entity_id="ent_total_01",
    )
    assert edge is not None
    assert edge.relation_type == DocumentRelationshipType.CONTAINS_ENTITY.value
    assert edge.source_id == "doc_inv_01"
    assert edge.target_id == "ent_total_01"


def test_explicit_document_linking(graph_builder, intelligence_engine):
    """Verifies explicit linking of documents (e.g. Invoice -> PO)."""
    inv = DocumentDescriptor(document_id="inv_01", document_type="invoice")
    po = DocumentDescriptor(document_id="po_01", document_type="purchase_order")
    
    intelligence_engine.register_document(graph_builder, inv)
    intelligence_engine.register_document(graph_builder, po)

    edge = intelligence_engine.link_documents(
        graph_builder,
        source_doc_id="inv_01",
        target_doc_id="po_01",
        relation_type=DocumentRelationshipType.REFERENCES_PO.value,
        confidence=0.98,
    )
    assert edge is not None
    assert edge.source_id == "doc_inv_01"
    assert edge.target_id == "doc_po_01"
    assert edge.relation_type == "references_po"
    assert edge.confidence == 0.98


def test_automated_packet_relationship_inference(graph_builder, intelligence_engine):
    """
    Verifies automated inference of cross-document relationships based on
    entities and metadata across Invoice, PO, and Delivery Receipt.
    """
    inv = DocumentDescriptor(document_id="inv_101", document_type="invoice")
    po = DocumentDescriptor(
        document_id="po_202",
        document_type="purchase_order",
        metadata={"po_number": "PO-202"},
    )
    rcpt = DocumentDescriptor(document_id="rcpt_303", document_type="delivery_receipt")

    intelligence_engine.register_document(graph_builder, inv)
    intelligence_engine.register_document(graph_builder, po)
    intelligence_engine.register_document(graph_builder, rcpt)

    # Invoice mentions PO number PO-202
    ent_po_ref = GraphNode(
        node_id="ent_po_ref_101",
        element_type=GraphElementType.CANONICAL_ENTITY,
        entity_type=EntityType.PURCHASE_ORDER_NUMBER.value,
        canonical_value="PO-202",
        display_name="PO: PO-202",
        source_document_ids=["inv_101"],
    )
    graph_builder.add_node(ent_po_ref)

    # Receipt mentions Invoice number INV_101
    ent_inv_ref = GraphNode(
        node_id="ent_inv_ref_303",
        element_type=GraphElementType.CANONICAL_ENTITY,
        entity_type=EntityType.INVOICE_NUMBER.value,
        canonical_value="INV_101",
        display_name="Invoice Ref: INV_101",
        source_document_ids=["rcpt_303"],
    )
    graph_builder.add_node(ent_inv_ref)

    # Run inference
    inferred_edges = intelligence_engine.infer_packet_relationships(graph_builder)

    assert len(inferred_edges) >= 2
    relations = [e.relation_type for e in inferred_edges]
    assert DocumentRelationshipType.REFERENCES_PO.value in relations
    assert DocumentRelationshipType.MATCHES_RECEIPT.value in relations


def test_query_entities_filtering(graph_builder, intelligence_engine):
    """Verifies query_entities filtering by entity type, search value, and document ID."""
    node1 = GraphNode(
        node_id="ent_pan_01",
        element_type=GraphElementType.CANONICAL_ENTITY,
        entity_type=EntityType.PAN_NUMBER.value,
        canonical_value="ABCPS1234F",
        display_name="PAN: ABCPS1234F",
        source_document_ids=["doc_pan_01"],
    )
    node2 = GraphNode(
        node_id="ent_pan_02",
        element_type=GraphElementType.CANONICAL_ENTITY,
        entity_type=EntityType.PAN_NUMBER.value,
        canonical_value="XYZPB5678G",
        display_name="PAN: XYZPB5678G",
        source_document_ids=["doc_invoice_01"],
    )
    node3 = GraphNode(
        node_id="ent_gst_01",
        element_type=GraphElementType.CANONICAL_ENTITY,
        entity_type=EntityType.GSTIN.value,
        canonical_value="27ABCPS1234F1Z5",
        display_name="GSTIN: 27ABCPS1234F1Z5",
        source_document_ids=["doc_invoice_01"],
    )
    graph_builder.add_node(node1)
    graph_builder.add_node(node2)
    graph_builder.add_node(node3)

    # Filter by entity_type
    pan_nodes = intelligence_engine.query_entities(graph_builder, entity_type=EntityType.PAN_NUMBER.value)
    assert len(pan_nodes) == 2

    # Filter by search_value
    xyz_nodes = intelligence_engine.query_entities(graph_builder, search_value="XYZPB")
    assert len(xyz_nodes) == 1
    assert xyz_nodes[0].canonical_value == "XYZPB5678G"

    # Filter by document_id
    inv_nodes = intelligence_engine.query_entities(graph_builder, document_id="doc_invoice_01")
    assert len(inv_nodes) == 2


def test_semantic_path_finding(graph_builder, intelligence_engine):
    """Verifies finding directed and undirected paths across multi-document entities."""
    doc_inv = DocumentDescriptor(document_id="inv_01", document_type="invoice")
    doc_po = DocumentDescriptor(document_id="po_01", document_type="purchase_order")
    intelligence_engine.register_document(graph_builder, doc_inv)
    intelligence_engine.register_document(graph_builder, doc_po)

    ent_vendor = GraphNode(
        node_id="ent_vendor_01",
        element_type=GraphElementType.CANONICAL_ENTITY,
        entity_type=EntityType.ORGANIZATION_NAME.value,
        canonical_value="Apex Corp",
        display_name="Vendor: Apex Corp",
        source_document_ids=["inv_01", "po_01"],
    )
    graph_builder.add_node(ent_vendor)

    # doc_inv -> references_po -> doc_po
    intelligence_engine.link_documents(
        graph_builder,
        source_doc_id="inv_01",
        target_doc_id="po_01",
        relation_type=DocumentRelationshipType.REFERENCES_PO.value,
    )
    # doc_po -> contains_entity -> ent_vendor
    intelligence_engine.link_document_to_entity(
        graph_builder,
        document_id="po_01",
        entity_id="ent_vendor_01",
    )

    # Find path from doc_inv_01 to ent_vendor_01
    path = intelligence_engine.find_path(
        graph_builder,
        source_id="doc_inv_01",
        target_id="ent_vendor_01",
    )

    assert path is not None
    assert path.path_length == 2
    assert path.source_id == "doc_inv_01"
    assert path.target_id == "ent_vendor_01"
    assert len(path.steps) == 3
    assert path.steps[0].node_id == "doc_inv_01"
    assert path.steps[1].node_id == "doc_po_01"
    assert path.steps[2].node_id == "ent_vendor_01"


def test_entity_neighborhood_extraction(graph_builder, intelligence_engine):
    """Verifies extracting k-hop ego subgraphs around an entity."""
    inv = DocumentDescriptor(document_id="inv_01", document_type="invoice")
    intelligence_engine.register_document(graph_builder, inv)

    ent1 = GraphNode(
        node_id="ent_total_01",
        element_type=GraphElementType.CANONICAL_ENTITY,
        entity_type=EntityType.TOTAL_AMOUNT.value,
        canonical_value=Decimal("5000"),
        display_name="Total",
        source_document_ids=["inv_01"],
    )
    graph_builder.add_node(ent1)
    intelligence_engine.link_document_to_entity(graph_builder, "inv_01", "ent_total_01")

    subgraph = intelligence_engine.get_entity_neighborhood(graph_builder, "doc_inv_01", hops=1)
    assert subgraph["center_id"] == "doc_inv_01"
    assert len(subgraph["nodes"]) == 2
    assert len(subgraph["edges"]) == 1


def test_packet_synthesis_report_three_way_match(graph_builder, intelligence_engine):
    """
    Verifies full packet synthesis report for a complete 3-way commercial match
    and shared entity identification.
    """
    inv = DocumentDescriptor(document_id="inv_01", document_type="invoice")
    po = DocumentDescriptor(document_id="po_01", document_type="purchase_order")
    rcpt = DocumentDescriptor(document_id="rcpt_01", document_type="delivery_receipt")

    intelligence_engine.register_document(graph_builder, inv)
    intelligence_engine.register_document(graph_builder, po)
    intelligence_engine.register_document(graph_builder, rcpt)

    # Link Inv -> PO and Inv -> Receipt
    intelligence_engine.link_documents(
        graph_builder, "inv_01", "po_01", DocumentRelationshipType.REFERENCES_PO.value
    )
    intelligence_engine.link_documents(
        graph_builder, "inv_01", "rcpt_01", DocumentRelationshipType.MATCHES_RECEIPT.value
    )

    # Shared Vendor Entity across all three
    vendor = GraphNode(
        node_id="ent_vendor_shared",
        element_type=GraphElementType.CANONICAL_ENTITY,
        entity_type=EntityType.ORGANIZATION_NAME.value,
        canonical_value="Tata Tele",
        display_name="Tata Tele",
        source_document_ids=["inv_01", "po_01", "rcpt_01"],
    )
    graph_builder.add_node(vendor)

    report = intelligence_engine.synthesize_packet(graph_builder)

    assert isinstance(report, PacketSynthesisReport)
    assert report.document_count == 3
    assert "invoice" in report.document_types
    assert "purchase_order" in report.document_types
    assert "delivery_receipt" in report.document_types
    assert report.three_way_match_status == ThreeWayMatchStatus.COMPLETE_MATCH
    assert "ent_vendor_shared" in report.shared_entities
    assert len(report.shared_entities["ent_vendor_shared"]) == 3
    assert len(report.cross_document_links) == 2
    assert len(report.discrepancies) == 0


def test_packet_synthesis_report_missing_receipt(graph_builder, intelligence_engine):
    """Verifies detecting missing receipt in commercial packet."""
    inv = DocumentDescriptor(document_id="inv_01", document_type="invoice")
    po = DocumentDescriptor(document_id="po_01", document_type="purchase_order")
    intelligence_engine.register_document(graph_builder, inv)
    intelligence_engine.register_document(graph_builder, po)

    report = intelligence_engine.synthesize_packet(graph_builder)
    assert report.three_way_match_status == ThreeWayMatchStatus.MISSING_RECEIPT
    assert any("Missing Delivery Receipt" in d for d in report.discrepancies)
