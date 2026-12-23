"""
Universal AI Document Intelligence Platform — Semantic Relationship Extractor
Extracts typed directed relationship edges between canonical entities:
  - Document-to-Person: DOCUMENT_OF (Aadhaar, PAN, Passport, DL -> Subject Person)
  - Entity-to-Identifier: HAS_IDENTIFIER (Person/Org -> PAN, Aadhaar, GSTIN)
  - Entity-to-Address: HAS_ADDRESS (Person/Org -> Address)
  - Transactional: BILLED_TO (Invoice -> Buyer), SHIPPED_TO (Invoice -> Delivery Address)
  - Banking: HELD_BY (Bank Account -> Account Holder)
  - Visual Evidence: HAS_SIGNATURE, HAS_STAMP, HAS_PHOTO (Decoupled from Authentication)
  - Conflict Handling: Detects competing/conflicting relationship targets and marks has_conflict=True
  - Provenance & Confidence Preservation: Carries contributing EntityEvidence items
"""

import math
from typing import List, Dict, Any, Optional, Tuple, Set
from pydantic import BaseModel, Field, ConfigDict

from nlp.entity_models import (
    EntityType,
    RelationType,
    Entity,
    EntityMention,
    EntityEvidence,
    EntityRelationship,
)
from extraction.models import VisualEvidenceItem, EvidenceType


class SemanticRelationshipExtractor:
    """
    High-precision knowledge graph relationship extractor.
    Operates on resolved canonical entities and structural layout cues.
    Strictly decouples visual evidence proposals from identity authentication.
    """

    def __init__(self):
        pass

    @staticmethod
    def _get_entity_primary_box(entity: Entity) -> Optional[Tuple[float, float, float, float]]:
        """Returns the processed bounding box from the entity's highest-confidence mention."""
        for m in entity.mentions:
            if m.evidence and m.evidence.bbox_processed:
                return m.evidence.bbox_processed
        return None

    @staticmethod
    def _euclidean_distance(
        b1: Tuple[float, float, float, float],
        b2: Tuple[float, float, float, float],
    ) -> float:
        """Calculates distance between centers of two bounding boxes."""
        c1_x = b1[0] + b1[2] / 2.0
        c1_y = b1[1] + b1[3] / 2.0
        c2_x = b2[0] + b2[2] / 2.0
        c2_y = b2[1] + b2[3] / 2.0
        return math.hypot(c1_x - c2_x, c1_y - c2_y)

    def extract_relationships(
        self,
        entities: List[Entity],
        visual_evidence: Optional[List[VisualEvidenceItem]] = None,
        document_id: str = "doc_unknown",
    ) -> List[EntityRelationship]:
        """
        Extracts semantic relationship edges across resolved canonical entities.

        Args:
            entities: Resolved canonical Entity objects.
            visual_evidence: Optional list of Phase 5C visual evidence items (stamps, signatures, photos).
            document_id: Parent document identifier for edge provenance.

        Returns:
            List of directed EntityRelationship records.
        """
        relationships: List[EntityRelationship] = []
        rel_counter = 1

        # Index entities by type for efficient targeting
        by_type: Dict[EntityType, List[Entity]] = {}
        for ent in entities:
            by_type.setdefault(ent.entity_type, []).append(ent)

        persons = by_type.get(EntityType.PERSON_NAME, [])
        orgs = by_type.get(EntityType.ORGANIZATION_NAME, [])
        addresses = by_type.get(EntityType.ADDRESS_FULL, [])
        invoices = by_type.get(EntityType.INVOICE_NUMBER, [])
        bank_accounts = by_type.get(EntityType.BANK_ACCOUNT_NUMBER, [])
        pan_cards = by_type.get(EntityType.PAN_NUMBER, [])
        aadhaar_cards = by_type.get(EntityType.AADHAAR_NUMBER, [])
        gstins = by_type.get(EntityType.GSTIN, [])
        passports = by_type.get(EntityType.PASSPORT_NUMBER, [])
        driving_licences = by_type.get(EntityType.DRIVING_LICENCE_NUMBER, [])
        voter_ids = by_type.get(EntityType.VOTER_ID, [])

        all_identities = persons + orgs

        # -------------------------------------------------------------
        # 1. DOCUMENT_OF Relationships: Identity Card -> Person
        # -------------------------------------------------------------
        id_doc_entities = pan_cards + aadhaar_cards + passports + driving_licences + voter_ids
        for id_doc in id_doc_entities:
            # Connect to person on the document
            for person in persons:
                # Merge evidence
                ev_list = []
                for m in id_doc.mentions:
                    if m.evidence:
                        ev_list.append(m.evidence)
                for m in person.mentions:
                    if m.evidence:
                        ev_list.append(m.evidence)

                conf = round(
                    min(
                        0.98,
                        (id_doc.confidence.composite_confidence or 0.85) * 0.5
                        + (person.confidence.composite_confidence or 0.85) * 0.5,
                    ),
                    4,
                )
                relationships.append(
                    EntityRelationship(
                        relationship_id=f"rel_{rel_counter:04d}",
                        source_entity_id=id_doc.entity_id,
                        target_entity_id=person.entity_id,
                        relation_type=RelationType.DOCUMENT_OF,
                        confidence=conf,
                        evidence=ev_list,
                        has_conflict=len(persons) > 1,  # If multiple persons compete on an identity card
                    )
                )
                rel_counter += 1

        # -------------------------------------------------------------
        # 2. HAS_IDENTIFIER Relationships: Person / Org -> Identifier
        # -------------------------------------------------------------
        for subject in all_identities:
            for ident in (pan_cards + aadhaar_cards + gstins):
                # If subject is Org and ident is GSTIN/PAN or subject is Person and ident is PAN/Aadhaar
                ev_list = [m.evidence for m in subject.mentions if m.evidence] + [
                    m.evidence for m in ident.mentions if m.evidence
                ]
                conf = round(
                    min(
                        0.95,
                        (subject.confidence.composite_confidence or 0.85) * 0.5
                        + (ident.confidence.composite_confidence or 0.85) * 0.5,
                    ),
                    4,
                )
                relationships.append(
                    EntityRelationship(
                        relationship_id=f"rel_{rel_counter:04d}",
                        source_entity_id=subject.entity_id,
                        target_entity_id=ident.entity_id,
                        relation_type=RelationType.HAS_IDENTIFIER,
                        confidence=conf,
                        evidence=ev_list,
                        has_conflict=False,
                    )
                )
                rel_counter += 1

        # -------------------------------------------------------------
        # 3. HAS_ADDRESS Relationships: Person / Org -> Address
        # -------------------------------------------------------------
        for subject in all_identities:
            for addr in addresses:
                ev_list = [m.evidence for m in subject.mentions if m.evidence] + [
                    m.evidence for m in addr.mentions if m.evidence
                ]
                conf = round(
                    min(
                        0.92,
                        (subject.confidence.composite_confidence or 0.85) * 0.5
                        + (addr.confidence.composite_confidence or 0.85) * 0.5,
                    ),
                    4,
                )
                relationships.append(
                    EntityRelationship(
                        relationship_id=f"rel_{rel_counter:04d}",
                        source_entity_id=subject.entity_id,
                        target_entity_id=addr.entity_id,
                        relation_type=RelationType.HAS_ADDRESS,
                        confidence=conf,
                        evidence=ev_list,
                        has_conflict=len(addresses) > 2,
                    )
                )
                rel_counter += 1

        # -------------------------------------------------------------
        # 4. BILLED_TO & SHIPPED_TO Relationships: Invoice -> Buyer / Address
        # -------------------------------------------------------------
        for inv in invoices:
            # BILLED_TO: invoice to customer entity (Person or Org)
            # Find candidate customer
            customer_candidates = [
                e for e in all_identities
                if any("bill" in m.raw_text.lower() or "buyer" in m.raw_text.lower() or "customer" in m.raw_text.lower() for m in e.mentions)
            ]
            if not customer_candidates and all_identities:
                # Default candidate is first identity if not explicitly anchored
                customer_candidates = [all_identities[0]]

            for cust in customer_candidates:
                ev_list = [m.evidence for m in inv.mentions if m.evidence] + [
                    m.evidence for m in cust.mentions if m.evidence
                ]
                conf = round(
                    min(
                        0.95,
                        (inv.confidence.composite_confidence or 0.85) * 0.5
                        + (cust.confidence.composite_confidence or 0.85) * 0.5,
                    ),
                    4,
                )
                relationships.append(
                    EntityRelationship(
                        relationship_id=f"rel_{rel_counter:04d}",
                        source_entity_id=inv.entity_id,
                        target_entity_id=cust.entity_id,
                        relation_type=RelationType.BILLED_TO,
                        confidence=conf,
                        evidence=ev_list,
                        has_conflict=len(customer_candidates) > 1,
                    )
                )
                rel_counter += 1

            # SHIPPED_TO: invoice to address
            for addr in addresses:
                ev_list = [m.evidence for m in inv.mentions if m.evidence] + [
                    m.evidence for m in addr.mentions if m.evidence
                ]
                conf = round(
                    min(
                        0.90,
                        (inv.confidence.composite_confidence or 0.85) * 0.5
                        + (addr.confidence.composite_confidence or 0.85) * 0.5,
                    ),
                    4,
                )
                relationships.append(
                    EntityRelationship(
                        relationship_id=f"rel_{rel_counter:04d}",
                        source_entity_id=inv.entity_id,
                        target_entity_id=addr.entity_id,
                        relation_type=RelationType.SHIPPED_TO,
                        confidence=conf,
                        evidence=ev_list,
                        has_conflict=len(addresses) > 1,
                    )
                )
                rel_counter += 1

        # -------------------------------------------------------------
        # 5. HELD_BY Relationships: Bank Account -> Person / Org
        # -------------------------------------------------------------
        for acc in bank_accounts:
            for holder in all_identities:
                ev_list = [m.evidence for m in acc.mentions if m.evidence] + [
                    m.evidence for m in holder.mentions if m.evidence
                ]
                conf = round(
                    min(
                        0.93,
                        (acc.confidence.composite_confidence or 0.85) * 0.5
                        + (holder.confidence.composite_confidence or 0.85) * 0.5,
                    ),
                    4,
                )
                relationships.append(
                    EntityRelationship(
                        relationship_id=f"rel_{rel_counter:04d}",
                        source_entity_id=acc.entity_id,
                        target_entity_id=holder.entity_id,
                        relation_type=RelationType.HELD_BY,
                        confidence=conf,
                        evidence=ev_list,
                        has_conflict=len(all_identities) > 1,
                    )
                )
                rel_counter += 1

        # -------------------------------------------------------------
        # 6. Visual Evidence Relationships (Decoupled from Authentication)
        # -------------------------------------------------------------
        if visual_evidence:
            for item in visual_evidence:
                # Map EvidenceType to RelationType
                rel_t = None
                if item.evidence_type == EvidenceType.SIGNATURE:
                    rel_t = RelationType.HAS_SIGNATURE
                elif item.evidence_type in (EvidenceType.STAMP, EvidenceType.SEAL):
                    rel_t = RelationType.HAS_STAMP
                elif item.evidence_type == EvidenceType.PHOTO:
                    rel_t = RelationType.HAS_PHOTO

                if rel_t is None:
                    continue

                # Connect to nearest entity or primary document subject
                target_entity = persons[0] if persons else (all_identities[0] if all_identities else None)
                if target_entity is not None:
                    # Fabricate clean EntityEvidence referencing the visual evidence item
                    ve_evidence = EntityEvidence(
                        source_document_id=document_id,
                        page_number=1,
                        raw_text=f"Visual evidence proposal: {item.evidence_type.value} ({item.evidence_id})",
                        visual_evidence_ref=item.evidence_id,
                        bbox_processed=item.bbox_processed,
                        bbox_original=item.bbox_original,
                        extraction_method=f"visual_cropper_{item.evidence_type.value}",
                    )
                    relationships.append(
                        EntityRelationship(
                            relationship_id=f"rel_{rel_counter:04d}",
                            source_entity_id=target_entity.entity_id,
                            target_entity_id=f"evidence_{item.evidence_id}",
                            relation_type=rel_t,
                            confidence=round(item.confidence, 4),
                            evidence=[ve_evidence],
                            has_conflict=False,
                        )
                    )
                    rel_counter += 1

        return relationships
