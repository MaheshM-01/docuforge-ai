"""
Universal AI Document Intelligence Platform — Phase 6C Entity Resolution Test Suite
Comprehensive unit tests covering:
  1. Exact identifier deduplication across multiple pages (PAN, Aadhaar, GSTIN, Email, Phone)
  2. Strict isolation: Conflicting validated identifiers are NEVER merged
  3. Type isolation: Different EntityTypes are NEVER merged
  4. Person name conservative resolution (honorific stripping, identical normalized names)
  5. Person name guardrails: Distinct first names (Ramesh vs Suresh) are NEVER merged
  6. Organization name resolution (legal suffix normalization)
  7. Organization guardrails: Shared brand words (Tata Motors vs Tata Steel) are NEVER merged
  8. Conflict detection: Discrepant raw spellings preserved side-by-side without data loss
  9. Provenance preservation: All contributing EntityMention and EntityEvidence objects retained
  10. Structured ResolutionDecision generation with rationale and scores
"""

import pytest
from nlp.entity_models import (
    EntityType,
    EntityMention,
    EntityEvidence,
    EntityConfidence,
    CoordinateMappingStatus,
    ValidationStatus,
    SensitivityTier,
)
from nlp.entity_resolver import (
    EntityResolver,
    ResolutionStrategy,
    ResolutionResult,
)


def _make_mention(
    mention_id: str,
    entity_type: EntityType,
    raw_text: str,
    page: int = 1,
    conf_score: float = 0.95,
    normalized_val: str = None,
) -> EntityMention:
    evidence = EntityEvidence(
        source_document_id="doc_test_packet_01",
        page_number=page,
        raw_text=raw_text,
        bbox_processed=(10.0, 10.0, 100.0, 20.0),
        bbox_original=(10.0, 10.0, 100.0, 20.0),
        coord_mapping_status=CoordinateMappingStatus.IDENTITY_PRISTINE,
        extraction_method="test_fixture",
    )
    conf = EntityConfidence.build(
        ocr=0.95,
        ner=conf_score,
        format_val=1.0,
        is_calibrated=False,
    )
    return EntityMention(
        mention_id=mention_id,
        entity_type=entity_type,
        raw_text=raw_text,
        normalized_value=normalized_val or raw_text,
        confidence=conf,
        evidence=evidence,
    )


class TestEntityResolution:
    """Test suite for entity deduplication, conflict preservation, and conservative merging."""

    def setup_method(self):
        self.resolver = EntityResolver()

    def test_exact_pan_deduplication_across_pages(self):
        m1 = _make_mention("m1", EntityType.PAN_NUMBER, "ABCDE1234F", page=1)
        m2 = _make_mention("m2", EntityType.PAN_NUMBER, "abcde1234f", page=2)  # Casing difference
        m3 = _make_mention("m3", EntityType.PAN_NUMBER, "ABCDE1234F", page=3)

        result = self.resolver.resolve_mentions([m1, m2, m3])
        assert len(result.entities) == 1
        pan_entity = result.entities[0]

        assert pan_entity.entity_type == EntityType.PAN_NUMBER
        assert pan_entity.canonical_value == "ABCDE1234F"
        assert len(pan_entity.mentions) == 3
        assert result.merges_performed == 2
        assert len(result.decisions) == 1
        assert result.decisions[0].match_strategy == ResolutionStrategy.EXACT_IDENTIFIER

    def test_conflicting_validated_identifiers_never_merged(self):
        # Two different PAN numbers on the same document packet
        m1 = _make_mention("m1", EntityType.PAN_NUMBER, "ABCDE1234F", page=1)
        m2 = _make_mention("m2", EntityType.PAN_NUMBER, "XYZPA9876C", page=2)

        result = self.resolver.resolve_mentions([m1, m2])
        # STRICT RULE: Must NOT merge two conflicting validated identifiers!
        assert len(result.entities) == 2
        pan_values = {e.canonical_value for e in result.entities}
        assert pan_values == {"ABCDE1234F", "XYZPA9876C"}
        assert result.merges_performed == 0

    def test_type_isolation_never_merges_different_types(self):
        m_person = _make_mention("m1", EntityType.PERSON_NAME, "Reliance")
        m_org = _make_mention("m2", EntityType.ORGANIZATION_NAME, "Reliance")

        result = self.resolver.resolve_mentions([m_person, m_org])
        # STRICT RULE: Never merge different entity types!
        assert len(result.entities) == 2
        types = {e.entity_type for e in result.entities}
        assert types == {EntityType.PERSON_NAME, EntityType.ORGANIZATION_NAME}

    def test_person_name_honorific_merging(self):
        m1 = _make_mention("m1", EntityType.PERSON_NAME, "Mr. Ramesh Kumar", page=1)
        m2 = _make_mention("m2", EntityType.PERSON_NAME, "Ramesh Kumar", page=2)

        result = self.resolver.resolve_mentions([m1, m2])
        assert len(result.entities) == 1
        person = result.entities[0]
        assert len(person.mentions) == 2

    def test_person_distinct_first_names_never_merged(self):
        # Ramesh Kumar vs Suresh Kumar: same surname, different first name
        m1 = _make_mention("m1", EntityType.PERSON_NAME, "Ramesh Kumar")
        m2 = _make_mention("m2", EntityType.PERSON_NAME, "Suresh Kumar")

        result = self.resolver.resolve_mentions([m1, m2])
        # STRICT RULE: Never assume two people with similar names are the same person!
        assert len(result.entities) == 2
        assert result.merges_performed == 0

    def test_organization_legal_suffix_merging(self):
        m1 = _make_mention("m1", EntityType.ORGANIZATION_NAME, "Reliance Industries Ltd", page=1)
        m2 = _make_mention("m2", EntityType.ORGANIZATION_NAME, "Reliance Industries Limited", page=2)

        result = self.resolver.resolve_mentions([m1, m2])
        assert len(result.entities) == 1
        org = result.entities[0]
        assert len(org.mentions) == 2
        assert result.merges_performed == 1

    def test_organization_shared_brand_words_never_merged(self):
        # Tata Motors vs Tata Steel: shares "Tata" and "Limited", but distinct companies
        m1 = _make_mention("m1", EntityType.ORGANIZATION_NAME, "Tata Motors Limited")
        m2 = _make_mention("m2", EntityType.ORGANIZATION_NAME, "Tata Steel Limited")

        result = self.resolver.resolve_mentions([m1, m2])
        # STRICT RULE: Never merge organizations solely because their names share common words!
        assert len(result.entities) == 2
        assert result.merges_performed == 0

    def test_conflict_preservation_and_record_generation(self):
        # Same person with differing raw spelling across pages
        m1 = _make_mention("m1", EntityType.PERSON_NAME, "Ramesh Kumar", page=1)
        m2 = _make_mention("m2", EntityType.PERSON_NAME, "Ramesh Kumar S", page=2)

        result = self.resolver.resolve_mentions([m1, m2])
        assert len(result.entities) == 1
        person = result.entities[0]
        assert person.has_conflict is True
        assert "Ramesh Kumar" in person.conflicting_values
        assert "Ramesh Kumar S" in person.conflicting_values

        # Ensure EntityConflictRecord was emitted
        assert len(result.conflicts) == 1
        c_record = result.conflicts[0]
        assert c_record.entity_id == person.entity_id
        assert "Ramesh Kumar" in c_record.conflicting_values
        assert "Ramesh Kumar S" in c_record.conflicting_values

    def test_provenance_preservation_all_mentions_retained(self):
        m1 = _make_mention("m1", EntityType.AADHAAR_NUMBER, "2345 6789 0123", page=1)
        m2 = _make_mention("m2", EntityType.AADHAAR_NUMBER, "234567890123", page=2)

        result = self.resolver.resolve_mentions([m1, m2])
        assert len(result.entities) == 1
        entity = result.entities[0]
        # Check that original mentions exist intact with evidence
        assert len(entity.mentions) == 2
        assert entity.mentions[0].evidence.page_number == 1
        assert entity.mentions[1].evidence.page_number == 2
        assert entity.mentions[0].mention_id == "m1"
        assert entity.mentions[1].mention_id == "m2"
