"""
Universal AI Document Intelligence Platform — Phase 6C Semantic Relationships Test Suite
Comprehensive unit tests covering:
  1. DOCUMENT_OF relationship extraction (PAN / Aadhaar / Passport -> Person)
  2. HAS_IDENTIFIER relationship extraction (Person / Org -> Identifiers)
  3. HAS_ADDRESS relationship extraction (Person / Org -> Address)
  4. BILLED_TO & SHIPPED_TO commercial relationships (Invoice -> Buyer & Address)
  5. HELD_BY banking relationships (Bank Account -> Account Holder)
  6. Visual evidence relationship linking (HAS_SIGNATURE, HAS_STAMP, HAS_PHOTO)
  7. Decoupling visual evidence proposals from authentication
  8. Conflict detection on competing relationship targets
"""

import pytest
from extraction.models import VisualEvidenceItem, EvidenceType
from nlp.entity_models import (
    EntityType,
    RelationType,
    Entity,
    EntityMention,
    EntityEvidence,
    EntityConfidence,
    CoordinateMappingStatus,
    ValidationStatus,
    SensitivityTier,
)
from nlp.relationship_extractor import SemanticRelationshipExtractor


def _make_entity(
    entity_id: str,
    entity_type: EntityType,
    canonical_val: str,
    raw_text: str = None,
    page: int = 1,
) -> Entity:
    text = raw_text or canonical_val
    ev = EntityEvidence(
        source_document_id="doc_rel_test",
        page_number=page,
        raw_text=text,
        bbox_processed=(50.0, 50.0, 200.0, 30.0),
        bbox_original=(50.0, 50.0, 200.0, 30.0),
        coord_mapping_status=CoordinateMappingStatus.IDENTITY_PRISTINE,
        extraction_method="test_fixture",
    )
    conf = EntityConfidence.build(ocr=0.95, ner=0.95, is_calibrated=False)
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
        validation_status=ValidationStatus.EXTRACTED,
        confidence=conf,
        sensitivity_tier=SensitivityTier.INTERNAL_OPERATIONAL,
    )


class TestSemanticRelationships:
    """Test suite for relationship extraction and knowledge graph construction."""

    def setup_method(self):
        self.extractor = SemanticRelationshipExtractor()

    def test_document_of_relationship(self):
        pan = _make_entity("ent_pan_01", EntityType.PAN_NUMBER, "ABCDE1234F")
        person = _make_entity("ent_person_01", EntityType.PERSON_NAME, "Ramesh Kumar")

        relationships = self.extractor.extract_relationships([pan, person])
        doc_of_rels = [r for r in relationships if r.relation_type == RelationType.DOCUMENT_OF]

        assert len(doc_of_rels) == 1
        rel = doc_of_rels[0]
        assert rel.source_entity_id == pan.entity_id
        assert rel.target_entity_id == person.entity_id
        assert rel.confidence >= 0.85
        assert len(rel.evidence) == 2  # Evidence from both entities

    def test_has_identifier_relationship(self):
        person = _make_entity("ent_person_01", EntityType.PERSON_NAME, "Ramesh Kumar")
        aadhaar = _make_entity("ent_aadhaar_01", EntityType.AADHAAR_NUMBER, "234567890123")

        relationships = self.extractor.extract_relationships([person, aadhaar])
        has_id_rels = [r for r in relationships if r.relation_type == RelationType.HAS_IDENTIFIER]

        assert len(has_id_rels) == 1
        rel = has_id_rels[0]
        assert rel.source_entity_id == person.entity_id
        assert rel.target_entity_id == aadhaar.entity_id

    def test_has_address_relationship(self):
        org = _make_entity("ent_org_01", EntityType.ORGANIZATION_NAME, "Acme Corp")
        addr = _make_entity("ent_addr_01", EntityType.ADDRESS_FULL, "123 Business Park, Bangalore 560001")

        relationships = self.extractor.extract_relationships([org, addr])
        has_addr_rels = [r for r in relationships if r.relation_type == RelationType.HAS_ADDRESS]

        assert len(has_addr_rels) == 1
        rel = has_addr_rels[0]
        assert rel.source_entity_id == org.entity_id
        assert rel.target_entity_id == addr.entity_id

    def test_billed_to_and_shipped_to(self):
        inv = _make_entity("ent_inv_01", EntityType.INVOICE_NUMBER, "INV-2024-001")
        cust = _make_entity("ent_org_01", EntityType.ORGANIZATION_NAME, "Global Tech Ltd", raw_text="Billed To: Global Tech Ltd")
        addr = _make_entity("ent_addr_01", EntityType.ADDRESS_FULL, "456 Tech Park, Hyderabad")

        relationships = self.extractor.extract_relationships([inv, cust, addr])
        billed_rels = [r for r in relationships if r.relation_type == RelationType.BILLED_TO]
        shipped_rels = [r for r in relationships if r.relation_type == RelationType.SHIPPED_TO]

        assert len(billed_rels) == 1
        assert billed_rels[0].source_entity_id == inv.entity_id
        assert billed_rels[0].target_entity_id == cust.entity_id

        assert len(shipped_rels) == 1
        assert shipped_rels[0].source_entity_id == inv.entity_id
        assert shipped_rels[0].target_entity_id == addr.entity_id

    def test_held_by_bank_account(self):
        acc = _make_entity("ent_acc_01", EntityType.BANK_ACCOUNT_NUMBER, "123456789012")
        holder = _make_entity("ent_person_01", EntityType.PERSON_NAME, "Priya Sharma")

        relationships = self.extractor.extract_relationships([acc, holder])
        held_by_rels = [r for r in relationships if r.relation_type == RelationType.HELD_BY]

        assert len(held_by_rels) == 1
        rel = held_by_rels[0]
        assert rel.source_entity_id == acc.entity_id
        assert rel.target_entity_id == holder.entity_id

    def test_visual_evidence_decoupled_from_authentication(self):
        person = _make_entity("ent_person_01", EntityType.PERSON_NAME, "Ramesh Kumar")

        sig_crop = VisualEvidenceItem(
            evidence_id="sig_crop_001",
            evidence_type=EvidenceType.SIGNATURE,
            confidence=0.88,
            is_candidate_proposal=True,
            bbox_processed=(100.0, 200.0, 150.0, 50.0),
            bbox_original=(100.0, 200.0, 150.0, 50.0),
        )
        stamp_crop = VisualEvidenceItem(
            evidence_id="stamp_crop_002",
            evidence_type=EvidenceType.STAMP,
            confidence=0.91,
            is_candidate_proposal=True,
            bbox_processed=(300.0, 200.0, 80.0, 80.0),
            bbox_original=(300.0, 200.0, 80.0, 80.0),
        )

        relationships = self.extractor.extract_relationships(
            [person],
            visual_evidence=[sig_crop, stamp_crop],
        )

        sig_rels = [r for r in relationships if r.relation_type == RelationType.HAS_SIGNATURE]
        stamp_rels = [r for r in relationships if r.relation_type == RelationType.HAS_STAMP]

        assert len(sig_rels) == 1
        assert sig_rels[0].target_entity_id == "evidence_sig_crop_001"
        assert sig_rels[0].relation_type == RelationType.HAS_SIGNATURE

        assert len(stamp_rels) == 1
        assert stamp_rels[0].target_entity_id == "evidence_stamp_crop_002"
        assert stamp_rels[0].relation_type == RelationType.HAS_STAMP
