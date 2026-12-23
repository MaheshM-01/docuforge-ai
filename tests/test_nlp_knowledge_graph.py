"""
Universal AI Document Intelligence Platform — Phase 6D Knowledge Graph Test Suite
Comprehensive unit tests covering:
  1. Graph construction from existing entities and relationships
  2. Stable canonical node IDs (never using display names)
  3. Multiple parallel relationship types between the same node pair (MultiDiGraph)
  4. Duplicate relationship handling
  5. Missing source node rejection
  6. Missing target node rejection
  7. Relationship direction verification
  8. Localized cycle rules for hierarchical relations (CONTAINS_LINE_ITEM)
  9. Valid semantic cycles across unrestricted relationship types
  10. Cross-page entity synthesis
  11. Cross-document packet provenance tracking
  12. Separate packet isolation
  13. Tenant boundary isolation
  14. Conflicting entity values preservation
  15. Visual evidence remains unverified (candidate proposals only)
  16. Coordinate mapping fallback remains unverified (UNTRANSFORMED_FALLBACK safeguard)
  17. Safe JSON serialization and deserialization (zero-pickle)
  18. Decimal and enum serialization without float corruption
  19. Empty graph behavior
  20. MasterKnowledgeGraphService end-to-end synthesis pipeline
"""

from decimal import Decimal
import json
import pytest

from nlp.entity_models import (
    EntityType,
    RelationType,
    ValidationStatus,
    SensitivityTier,
    CoordinateMappingStatus,
    EntityEvidence,
    EntityConfidence,
    EntityMention,
    Entity,
    EntityRelationship,
)
from extraction.models import VisualEvidenceItem, EvidenceType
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
)
from nlp.graph_service import (
    MasterKnowledgeGraphService,
)


def _make_test_entity(
    entity_id: str,
    entity_type: EntityType,
    canonical_val: any,
    raw_text: str = None,
    doc_id: str = "doc_packet_1",
    page: int = 1,
    coord_status: CoordinateMappingStatus = CoordinateMappingStatus.IDENTITY_PRISTINE,
    conf_score: float = 0.95,
    has_conflict: bool = False,
    conflicting_vals: list = None,
    tenant_id: str = None,
) -> Entity:
    text = raw_text or str(canonical_val)
    ev = EntityEvidence(
        source_document_id=doc_id,
        page_number=page,
        raw_text=text,
        bbox_processed=(10.0, 20.0, 100.0, 30.0),
        bbox_original=(10.0, 20.0, 100.0, 30.0),
        coord_mapping_status=coord_status,
        extraction_method="test_fixture",
    )
    conf = EntityConfidence.build(ocr=0.95, ner=conf_score, is_calibrated=False)
    mention = EntityMention(
        mention_id=f"men_{entity_id}",
        entity_type=entity_type,
        raw_text=text,
        normalized_value=canonical_val,
        confidence=conf,
        evidence=ev,
    )
    return Entity(
        entity_id=entity_id,
        entity_type=entity_type,
        canonical_value=canonical_val,
        display_name=text,
        mentions=[mention],
        confidence=conf,
        validation_status=ValidationStatus.EXTRACTED,
        sensitivity_tier=SensitivityTier.INTERNAL_OPERATIONAL,
        has_conflict=has_conflict,
        conflicting_values=conflicting_vals or [],
    )


def _make_test_edge(
    rel_id: str,
    src: str,
    tgt: str,
    rel_type: RelationType,
    conf: float = 0.90,
    has_conflict: bool = False,
) -> EntityRelationship:
    ev = EntityEvidence(
        source_document_id="doc_packet_1",
        page_number=1,
        raw_text=f"{src}->{tgt}",
        coord_mapping_status=CoordinateMappingStatus.IDENTITY_PRISTINE,
    )
    return EntityRelationship(
        relationship_id=rel_id,
        source_entity_id=src,
        target_entity_id=tgt,
        relation_type=rel_type,
        confidence=conf,
        evidence=[ev],
        has_conflict=has_conflict,
    )


class TestKnowledgeGraphBuilder:
    """Test suite for NetworkX MultiDiGraph knowledge graph builder and rules."""

    def test_1_graph_construction_from_entities_and_relationships(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_01")
        e1 = _make_test_entity("ent_inv_01", EntityType.INVOICE_NUMBER, "INV-100")
        e2 = _make_test_entity("ent_cust_01", EntityType.ORGANIZATION_NAME, "Acme Corp")
        builder.add_entity_node(e1)
        builder.add_entity_node(e2)

        rel = _make_test_edge("rel_01", "ent_inv_01", "ent_cust_01", RelationType.BILLED_TO)
        edge = builder.add_relationship_edge(rel)

        assert edge is not None
        assert builder.nx_graph.number_of_nodes() == 2
        assert builder.nx_graph.number_of_edges() == 1
        assert "ent_inv_01" in builder.nx_graph
        assert "ent_cust_01" in builder.nx_graph

    def test_2_stable_canonical_node_ids_not_display_names(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_01")
        # Display name has spaces/special characters
        e = _make_test_entity("ent_pan_001", EntityType.PAN_NUMBER, "ABCDE1234F", raw_text="PAN Number: ABCDE1234F")
        node = builder.add_entity_node(e)

        # STRICT RULE: Node ID must be the canonical entity ID, NOT display name
        assert node.node_id == "ent_pan_001"
        assert "ent_pan_001" in builder.nx_graph
        assert "PAN Number: ABCDE1234F" not in builder.nx_graph

    def test_3_multiple_parallel_relationships_between_same_pair(self):
        # Organization and Address can have both HAS_ADDRESS and SHIPPED_TO
        builder = KnowledgeGraphBuilder(packet_id="packet_01")
        org = _make_test_entity("ent_org_01", EntityType.ORGANIZATION_NAME, "Beta LLC")
        addr = _make_test_entity("ent_addr_01", EntityType.ADDRESS_FULL, "100 MG Road")
        builder.add_entity_node(org)
        builder.add_entity_node(addr)

        r1 = _make_test_edge("rel_01", "ent_org_01", "ent_addr_01", RelationType.HAS_ADDRESS)
        r2 = _make_test_edge("rel_02", "ent_org_01", "ent_addr_01", RelationType.SHIPPED_TO)
        
        edge1 = builder.add_relationship_edge(r1)
        edge2 = builder.add_relationship_edge(r2)

        assert edge1 is not None and edge2 is not None
        # MultiDiGraph preserves parallel edges
        assert builder.nx_graph.number_of_edges() == 2
        edge_data = builder.nx_graph.get_edge_data("ent_org_01", "ent_addr_01")
        assert len(edge_data) == 2
        assert "rel_01" in edge_data
        assert "rel_02" in edge_data

    def test_4_duplicate_relationship_id_rejection(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_01")
        e1 = _make_test_entity("e1", EntityType.PERSON_NAME, "Amit")
        e2 = _make_test_entity("e2", EntityType.ADDRESS_FULL, "Delhi")
        builder.add_entity_node(e1)
        builder.add_entity_node(e2)

        r1 = _make_test_edge("rel_dup_01", "e1", "e2", RelationType.HAS_ADDRESS)
        r2 = _make_test_edge("rel_dup_01", "e1", "e2", RelationType.HAS_ADDRESS)

        edge1 = builder.add_relationship_edge(r1)
        edge2 = builder.add_relationship_edge(r2)

        assert edge1 is not None
        assert edge2 is None  # Duplicate rejected
        assert builder.nx_graph.number_of_edges() == 1
        assert any(f.finding_type == "duplicate_edge_id" for f in builder.validation_findings)

    def test_5_missing_source_node_rejection(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_01")
        tgt = _make_test_entity("ent_target_01", EntityType.ADDRESS_FULL, "Mumbai")
        builder.add_entity_node(tgt)

        # Source 'ent_missing_01' does not exist
        r = _make_test_edge("rel_err_01", "ent_missing_01", "ent_target_01", RelationType.HAS_ADDRESS)
        edge = builder.add_relationship_edge(r)

        assert edge is None
        assert builder.nx_graph.number_of_edges() == 0
        assert any(f.finding_type == "missing_source" for f in builder.validation_findings)

    def test_6_missing_target_node_rejection(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_01")
        src = _make_test_entity("ent_src_01", EntityType.PERSON_NAME, "Ramesh")
        builder.add_entity_node(src)

        # Target 'ent_missing_tgt' does not exist
        r = _make_test_edge("rel_err_02", "ent_src_01", "ent_missing_tgt", RelationType.HAS_ADDRESS)
        edge = builder.add_relationship_edge(r)

        assert edge is None
        assert builder.nx_graph.number_of_edges() == 0
        assert any(f.finding_type == "missing_target" for f in builder.validation_findings)

    def test_7_relationship_direction_preserved(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_01")
        inv = _make_test_entity("inv1", EntityType.INVOICE_NUMBER, "INV-001")
        cust = _make_test_entity("cust1", EntityType.ORGANIZATION_NAME, "Acme")
        builder.add_entity_node(inv)
        builder.add_entity_node(cust)

        r = _make_test_edge("r_billed", "inv1", "cust1", RelationType.BILLED_TO)
        builder.add_relationship_edge(r)

        # Directed edge: inv1 -> cust1 exists; cust1 -> inv1 does NOT exist
        assert builder.nx_graph.has_edge("inv1", "cust1")
        assert not builder.nx_graph.has_edge("cust1", "inv1")

    def test_8_localized_cycle_rules_hierarchical_relations(self):
        # CONTAINS_LINE_ITEM is strictly hierarchical; a cycle must be rejected
        builder = KnowledgeGraphBuilder(packet_id="packet_01")
        inv = _make_test_entity("inv1", EntityType.INVOICE_NUMBER, "INV-001")
        item1 = _make_test_entity("item1", EntityType.LINE_ITEM_DESCRIPTION, "Widgets")
        item2 = _make_test_entity("item2", EntityType.LINE_ITEM_DESCRIPTION, "Sub-Widgets")
        builder.add_entity_node(inv)
        builder.add_entity_node(item1)
        builder.add_entity_node(item2)

        # inv -> item1 -> item2
        r1 = _make_test_edge("rel_c1", "inv1", "item1", RelationType.CONTAINS_LINE_ITEM)
        r2 = _make_test_edge("rel_c2", "item1", "item2", RelationType.CONTAINS_LINE_ITEM)
        builder.add_relationship_edge(r1)
        builder.add_relationship_edge(r2)

        # Attempting cycle: item2 -> inv1
        r_cycle = _make_test_edge("rel_cycle", "item2", "inv1", RelationType.CONTAINS_LINE_ITEM)
        edge_res = builder.add_relationship_edge(r_cycle)

        # STRICT RULE: Localized cycle rejected, finding logged, source preserved in rejected_edges
        assert edge_res is None
        assert builder.nx_graph.number_of_edges() == 2
        assert len(builder.rejected_edges) == 1
        assert builder.rejected_edges[0].edge_id == "rel_cycle"
        assert any(f.finding_type == "rejected_cycle" for f in builder.validation_findings)

    def test_9_valid_cycles_across_unrestricted_relationship_types(self):
        # Ordinary semantic relations (e.g. ASSOCIATED_WITH, HELD_BY, DOCUMENT_OF) may form cycles
        builder = KnowledgeGraphBuilder(packet_id="packet_01")
        p1 = _make_test_entity("p1", EntityType.PERSON_NAME, "Alice")
        p2 = _make_test_entity("p2", EntityType.PERSON_NAME, "Bob")
        builder.add_entity_node(p1)
        builder.add_entity_node(p2)

        # Bidirectional relationship: p1 -> p2 and p2 -> p1
        r1 = _make_test_edge("rel_assoc_1", "p1", "p2", RelationType.ASSOCIATED_WITH)
        r2 = _make_test_edge("rel_assoc_2", "p2", "p1", RelationType.ASSOCIATED_WITH)

        edge1 = builder.add_relationship_edge(r1)
        edge2 = builder.add_relationship_edge(r2)

        # STRICT RULE: Semantic cycles are VALID; no global DAG constraint!
        assert edge1 is not None and edge2 is not None
        assert builder.nx_graph.number_of_edges() == 2
        assert len(builder.rejected_edges) == 0

    def test_10_cross_page_entity_synthesis(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_multi_page")
        # Entity with mentions on page 1, 2, and 3
        ev1 = EntityEvidence(source_document_id="doc1", page_number=1, raw_text="PAN: ABCDE1234F", coord_mapping_status=CoordinateMappingStatus.IDENTITY_PRISTINE)
        ev2 = EntityEvidence(source_document_id="doc1", page_number=2, raw_text="ABCDE1234F", coord_mapping_status=CoordinateMappingStatus.IDENTITY_PRISTINE)
        ev3 = EntityEvidence(source_document_id="doc1", page_number=3, raw_text="ABCDE1234F", coord_mapping_status=CoordinateMappingStatus.IDENTITY_PRISTINE)
        
        conf = EntityConfidence.build(ocr=0.95, ner=0.98, is_calibrated=False)
        m1 = EntityMention(mention_id="m1", entity_type=EntityType.PAN_NUMBER, raw_text="ABCDE1234F", confidence=conf, evidence=ev1)
        m2 = EntityMention(mention_id="m2", entity_type=EntityType.PAN_NUMBER, raw_text="ABCDE1234F", confidence=conf, evidence=ev2)
        m3 = EntityMention(mention_id="m3", entity_type=EntityType.PAN_NUMBER, raw_text="ABCDE1234F", confidence=conf, evidence=ev3)

        entity = Entity(
            entity_id="ent_pan_synthesized",
            entity_type=EntityType.PAN_NUMBER,
            canonical_value="ABCDE1234F",
            display_name="ABCDE1234F",
            mentions=[m1, m2, m3],
            confidence=conf,
            validation_status=ValidationStatus.FORMAT_VALID,
            sensitivity_tier=SensitivityTier.PII_STANDARD,
        )

        node = builder.add_entity_node(entity)
        assert node.node_id == "ent_pan_synthesized"
        assert node.page_provenance == [1, 2, 3]
        assert node.source_mention_ids == ["m1", "m2", "m3"]

    def test_11_cross_document_packet_provenance(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_multi_doc")
        # Mentions across two distinct files in the same packet
        ev_a = EntityEvidence(source_document_id="invoice_pdf", page_number=1, raw_text="Acme Corp", coord_mapping_status=CoordinateMappingStatus.IDENTITY_PRISTINE)
        ev_b = EntityEvidence(source_document_id="po_pdf", page_number=1, raw_text="Acme Corp", coord_mapping_status=CoordinateMappingStatus.IDENTITY_PRISTINE)
        
        conf = EntityConfidence.build(ocr=0.95, ner=0.95, is_calibrated=False)
        m_a = EntityMention(mention_id="ma", entity_type=EntityType.ORGANIZATION_NAME, raw_text="Acme Corp", confidence=conf, evidence=ev_a)
        m_b = EntityMention(mention_id="mb", entity_type=EntityType.ORGANIZATION_NAME, raw_text="Acme Corp", confidence=conf, evidence=ev_b)

        org = Entity(
            entity_id="ent_org_cross_doc",
            entity_type=EntityType.ORGANIZATION_NAME,
            canonical_value="Acme Corp",
            display_name="Acme Corp",
            mentions=[m_a, m_b],
            confidence=conf,
            validation_status=ValidationStatus.EXTRACTED,
            sensitivity_tier=SensitivityTier.PUBLIC,
        )

        node = builder.add_entity_node(org)
        assert node.source_document_ids == ["invoice_pdf", "po_pdf"]
        assert builder.to_document_knowledge_graph().document_ids == ["invoice_pdf", "po_pdf"]

    def test_12_separate_packet_isolation(self):
        # Packet A and Packet B must have separate graphs and distinct packet_ids
        builder_a = KnowledgeGraphBuilder(packet_id="packet_customer_A")
        builder_b = KnowledgeGraphBuilder(packet_id="packet_customer_B")

        e_a = _make_test_entity("ent_pan_1", EntityType.PAN_NUMBER, "ABCDE1234F", doc_id="doc_A")
        e_b = _make_test_entity("ent_pan_1", EntityType.PAN_NUMBER, "ABCDE1234F", doc_id="doc_B")

        builder_a.add_entity_node(e_a)
        builder_b.add_entity_node(e_b)

        graph_a = builder_a.to_document_knowledge_graph()
        graph_b = builder_b.to_document_knowledge_graph()

        assert graph_a.packet_id == "packet_customer_A"
        assert graph_b.packet_id == "packet_customer_B"
        assert graph_a.graph_id != graph_b.graph_id

    def test_13_tenant_boundary_isolation(self):
        # Graph scoped to tenant_101
        builder = KnowledgeGraphBuilder(packet_id="packet_01", tenant_id="tenant_101")
        e_valid = _make_test_entity("ent_1", EntityType.PERSON_NAME, "Alice", tenant_id="tenant_101")
        builder.add_entity_node(e_valid)

        # Entity asserting conflicting tenant_202 must be rejected
        e_invalid = _make_test_entity("ent_2", EntityType.PERSON_NAME, "Bob")
        e_invalid_node = GraphNode(
            node_id="ent_2",
            element_type=GraphElementType.CANONICAL_ENTITY,
            entity_type="person_name",
            canonical_value="Bob",
            display_name="Bob",
            tenant_id="tenant_202",  # Mismatch!
        )

        with pytest.raises(ValueError, match="Tenant boundary violation"):
            builder.add_node(e_invalid_node)

        assert "ent_2" not in builder.nx_graph
        assert any(f.finding_type == "tenant_mismatch" for f in builder.validation_findings)

    def test_14_conflicting_entity_values_preservation(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_01")
        e = _make_test_entity(
            "ent_person_conflicted",
            EntityType.PERSON_NAME,
            "Ramesh Kumar",
            has_conflict=True,
            conflicting_vals=["Ramesh Kumar", "Ramesh Kumar S"],
        )
        node = builder.add_entity_node(e)

        assert node.has_conflict is True
        assert node.conflicting_values == ["Ramesh Kumar", "Ramesh Kumar S"]
        # Ensure graph node attributes retain conflict
        assert builder.nx_graph.nodes["ent_person_conflicted"]["has_conflict"] is True

    def test_15_visual_evidence_remains_unverified_proposal(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_01")
        person = _make_test_entity("p1", EntityType.PERSON_NAME, "Rajesh")
        builder.add_entity_node(person)

        sig_crop = VisualEvidenceItem(
            evidence_id="sig_item_01",
            evidence_type=EvidenceType.SIGNATURE,
            confidence=0.88,
            is_candidate_proposal=True,
            bbox_processed=(10.0, 50.0, 80.0, 30.0),
            bbox_original=(10.0, 50.0, 80.0, 30.0),
        )
        sig_node = builder.add_visual_proposal_node(sig_crop, document_id="doc1", page_number=1)

        # Check node attributes
        assert sig_node.element_type == GraphElementType.VISUAL_PROPOSAL
        assert sig_node.is_coordinate_verified is False  # Safeguard: proposal coordinates unverified
        assert sig_node.metadata["is_candidate_proposal"] is True

        # Link edge
        rel = _make_test_edge("rel_sig_01", "p1", "evidence_sig_item_01", RelationType.HAS_SIGNATURE)
        edge = builder.add_relationship_edge(rel)

        assert edge is not None
        assert edge.is_visual_proposal is True

    def test_16_coordinate_mapping_fallback_safeguard(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_01")
        # Entity with UNTRANSFORMED_FALLBACK coordinate status
        e = _make_test_entity(
            "ent_fallback_01",
            EntityType.PAN_NUMBER,
            "ABCDE1234F",
            coord_status=CoordinateMappingStatus.UNTRANSFORMED_FALLBACK,
        )
        node = builder.add_entity_node(e)

        # STRICT SAFEGUARD: Untransformed fallback must NOT be labeled verified!
        assert node.is_coordinate_verified is False
        assert node.coordinate_mapping_status == CoordinateMappingStatus.UNTRANSFORMED_FALLBACK
        assert any(f.finding_type == "unverified_coordinates" for f in builder.validation_findings)

    def test_17_safe_json_serialization_and_deserialization(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_json_01")
        e1 = _make_test_entity("n1", EntityType.ORGANIZATION_NAME, "Tech Corp")
        e2 = _make_test_entity("n2", EntityType.ADDRESS_FULL, "Bangalore")
        builder.add_entity_node(e1)
        builder.add_entity_node(e2)

        rel = _make_test_edge("rel_json_01", "n1", "n2", RelationType.HAS_ADDRESS)
        builder.add_relationship_edge(rel)

        # Export to JSON
        json_str = builder.to_json()
        assert isinstance(json_str, str)
        assert "packet_json_01" in json_str

        # Reconstruct from JSON (Zero pickle!)
        rebuilt = KnowledgeGraphBuilder.from_json(json_str)
        assert rebuilt.packet_id == "packet_json_01"
        assert rebuilt.nx_graph.number_of_nodes() == 2
        assert rebuilt.nx_graph.number_of_edges() == 1
        assert "n1" in rebuilt.nodes_dict
        assert "n2" in rebuilt.nodes_dict
        assert rebuilt.edges_list[0].edge_id == "rel_json_01"

    def test_18_decimal_and_enum_serialization_fidelity(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_decimal")
        # Entity holding high-precision Decimal monetary amount
        e = _make_test_entity("ent_amt_01", EntityType.TOTAL_AMOUNT, Decimal("125000.5055"))
        builder.add_entity_node(e)

        json_str = builder.to_json()
        rebuilt = KnowledgeGraphBuilder.from_json(json_str)
        node = rebuilt.nodes_dict["ent_amt_01"]

        # ZERO FLOAT CORRUPTION: Value must be exactly Decimal('125000.5055')
        assert isinstance(node.canonical_value, Decimal)
        assert node.canonical_value == Decimal("125000.5055")
        assert node.sensitivity_tier == SensitivityTier.INTERNAL_OPERATIONAL

    def test_19_empty_graph_behavior(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_empty")
        graph_obj = builder.to_document_knowledge_graph()

        assert graph_obj.node_count == 0
        assert graph_obj.edge_count == 0
        assert graph_obj.document_ids == []
        assert graph_obj.validation_findings == []

        # Empty graph serialization roundtrip
        json_str = builder.to_json()
        rebuilt = KnowledgeGraphBuilder.from_json(json_str)
        assert rebuilt.nx_graph.number_of_nodes() == 0
        assert rebuilt.nx_graph.number_of_edges() == 0

    def test_20_master_service_end_to_end_synthesis_pipeline(self):
        service = MasterKnowledgeGraphService()

        # Multi-page mentions in a document packet
        ev1 = EntityEvidence(source_document_id="doc_caf_01", page_number=1, raw_text="Rahul Verma", coord_mapping_status=CoordinateMappingStatus.IDENTITY_PRISTINE)
        ev2 = EntityEvidence(source_document_id="doc_caf_01", page_number=2, raw_text="ABCDE1234F", coord_mapping_status=CoordinateMappingStatus.IDENTITY_PRISTINE)
        
        conf = EntityConfidence.build(ocr=0.95, ner=0.98, is_calibrated=False)
        m1 = EntityMention(mention_id="m1", entity_type=EntityType.PERSON_NAME, raw_text="Rahul Verma", confidence=conf, evidence=ev1)
        m2 = EntityMention(mention_id="m2", entity_type=EntityType.PAN_NUMBER, raw_text="ABCDE1234F", confidence=conf, evidence=ev2)

        sig_crop = VisualEvidenceItem(
            evidence_id="sig_proposal_01",
            evidence_type=EvidenceType.SIGNATURE,
            confidence=0.89,
            bbox_processed=(100.0, 200.0, 150.0, 50.0),
            bbox_original=(100.0, 200.0, 150.0, 50.0),
        )

        # Run master synthesis
        doc_graph = service.synthesize_document_packet(
            mentions=[m1, m2],
            visual_evidence=[sig_crop],
            packet_id="packet_caf_100",
            tenant_id="tenant_acme",
        )

        assert isinstance(doc_graph, DocumentKnowledgeGraph)
        assert doc_graph.packet_id == "packet_caf_100"
        assert doc_graph.tenant_id == "tenant_acme"
        # Nodes: Person, PAN, and Visual Proposal Node
        assert doc_graph.node_count == 3
        # Relationships extracted: DOCUMENT_OF, HAS_IDENTIFIER, HAS_SIGNATURE
        assert doc_graph.edge_count >= 2
        rel_types = [e.relation_type for e in doc_graph.edges]
        assert RelationType.DOCUMENT_OF.value in rel_types
        assert RelationType.HAS_SIGNATURE.value in rel_types

    def test_21_duplicate_node_id_identical_content_idempotent(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_idem")
        e1 = _make_test_entity("ent_idem_01", EntityType.ORGANIZATION_NAME, "Acme Corp")
        e1_same = _make_test_entity("ent_idem_01", EntityType.ORGANIZATION_NAME, "Acme Corp")

        node1 = builder.add_entity_node(e1)
        node2 = builder.add_entity_node(e1_same)

        assert node1 is not None and node2 is not None
        assert node1.node_id == node2.node_id
        # Idempotent registration preserves single node and zero duplicate findings
        assert builder.nx_graph.number_of_nodes() == 1
        assert len(builder.nodes_dict) == 1
        assert not any(f.finding_type == "duplicate_node_id" for f in builder.validation_findings)

    def test_22_duplicate_node_id_conflicting_content_rejected(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_conflict_node")
        e_orig = _make_test_entity("ent_dup_01", EntityType.ORGANIZATION_NAME, "Original Corp")
        builder.add_entity_node(e_orig)

        # Attempt to overwrite ent_dup_01 with a conflicting person entity
        e_conflict = _make_test_entity("ent_dup_01", EntityType.PERSON_NAME, "Conflicting Person")
        res_node = builder.add_node(
            GraphNode(
                node_id="ent_dup_01",
                element_type=GraphElementType.CANONICAL_ENTITY,
                entity_type="person_name",
                canonical_value="Conflicting Person",
                display_name="Conflicting Person",
            )
        )

        # Conflicting second node must be rejected deterministically
        assert res_node is None
        # Original registered node must be preserved completely
        assert builder.nodes_dict["ent_dup_01"].canonical_value == "Original Corp"
        assert builder.nodes_dict["ent_dup_01"].entity_type == "organization_name"
        assert builder.nx_graph.nodes["ent_dup_01"]["canonical_value"] == "Original Corp"
        # Structured duplicate_node_id validation finding recorded
        assert any(f.finding_type == "duplicate_node_id" for f in builder.validation_findings)

    def test_23_same_display_name_different_canonical_ids_accepted(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_same_display")
        # Two distinct individuals who happen to share the same name
        p1 = _make_test_entity("ent_person_001", EntityType.PERSON_NAME, "Ramesh Kumar")
        p2 = _make_test_entity("ent_person_002", EntityType.PERSON_NAME, "Ramesh Kumar")

        n1 = builder.add_entity_node(p1)
        n2 = builder.add_entity_node(p2)

        assert n1.node_id == "ent_person_001"
        assert n2.node_id == "ent_person_002"
        assert builder.nx_graph.number_of_nodes() == 2
        assert "ent_person_001" in builder.nx_graph
        assert "ent_person_002" in builder.nx_graph

    def test_24_existing_edges_remain_intact_after_duplicate_node_rejection(self):
        builder = KnowledgeGraphBuilder(packet_id="packet_edge_intact")
        e1 = _make_test_entity("e1", EntityType.INVOICE_NUMBER, "INV-001")
        e2 = _make_test_entity("e2", EntityType.ORGANIZATION_NAME, "Acme Corp")
        builder.add_entity_node(e1)
        builder.add_entity_node(e2)

        rel = _make_test_edge("rel_intact_01", "e1", "e2", RelationType.BILLED_TO)
        builder.add_relationship_edge(rel)
        assert builder.nx_graph.number_of_edges() == 1

        # Attempt to submit conflicting node e1
        conflicting_e1 = GraphNode(
            node_id="e1",
            element_type=GraphElementType.CANONICAL_ENTITY,
            entity_type="person_name",
            canonical_value="Conflict",
            display_name="Conflict",
        )
        res = builder.add_node(conflicting_e1)
        assert res is None  # Rejected

        # Existing edge must remain completely intact
        assert builder.nx_graph.number_of_edges() == 1
        assert builder.nx_graph.has_edge("e1", "e2")
        edge_data = builder.nx_graph.get_edge_data("e1", "e2")
        assert "rel_intact_01" in edge_data
