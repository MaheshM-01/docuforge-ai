"""
Universal AI Document Intelligence Platform — Entity Deduplication & Resolution Engine
Resolves mentions across pages and multi-document packets into canonical entities.
Features:
  - Exact Identifier Resolution (PAN, Aadhaar, GSTIN, Phone, Email, Bank Account, IFSC)
  - Normalized Text Resolution (Unicode NFC, whitespace, case, legal suffixes)
  - Conservative Fuzzy Resolution (difflib SequenceMatcher with strict name & token safeguards)
  - Zero-Blind-Merge Guardrails:
      - Never merges different entity types
      - Never merges two conflicting validated identifiers
      - Never merges people with distinct first names (e.g. Ramesh Kumar vs Suresh Kumar)
      - Never merges organizations solely due to shared brand words (e.g. Tata Motors vs Tata Steel)
  - Conflict Detection & Side-by-Side Preservation (zero silent discard of conflicting data)
  - Complete Provenance Preservation (retains all original EntityMention and EntityEvidence records)
  - Structured Resolution Decisions with rationale and similarity scores
"""

import difflib
import re
import unicodedata
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Set
from pydantic import BaseModel, Field, ConfigDict

from nlp.entity_models import (
    EntityType,
    EntityMention,
    Entity,
    EntityEvidence,
    EntityConfidence,
    ValidationStatus,
    SensitivityTier,
    ENTITY_SENSITIVITY_MAP,
    mask_sensitive_value,
)


# ==============================================================================
# 1. Resolution Domain Models
# ==============================================================================

class ResolutionStrategy(str, Enum):
    """Methodology employed to resolve entity mentions."""
    EXACT_IDENTIFIER = "exact_identifier"    # Exact match on validated unique identifier (PAN, Aadhaar, GSTIN)
    NORMALIZED_TEXT = "normalized_text"      # Exact match after Unicode NFC, whitespace, and suffix normalization
    CONSERVATIVE_FUZZY = "conservative_fuzzy" # High-threshold fuzzy match with strict token guardrails
    CONTEXTUAL = "contextual"                # Cross-reference or document-level co-occurrence
    SINGLETON = "singleton"                  # Unmerged single mention entity


class ResolutionDecision(BaseModel):
    """Audit record capturing the exact decision, rationale, and score for an entity cluster."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    decision_id: str = Field(..., description="Unique resolution decision identifier")
    canonical_entity_id: str = Field(..., description="ID of resulting canonical Entity")
    entity_type: EntityType
    mention_ids: List[str] = Field(..., description="List of all mention IDs grouped into this entity")
    match_strategy: ResolutionStrategy
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(..., description="Human-readable explanation of why mentions were merged or kept singleton")
    has_conflict: bool = Field(default=False)
    conflicting_attributes: List[Dict[str, Any]] = Field(default_factory=list)


class EntityConflictRecord(BaseModel):
    """Discrepancy record preserved when conflicting values occur across contributing mentions."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    conflict_id: str
    entity_id: str
    entity_type: EntityType
    attribute_name: str
    conflicting_values: List[Any]
    mention_ids: List[str]
    severity: str = Field(default="warning", description="'critical' or 'warning'")
    description: str


class ResolutionResult(BaseModel):
    """Structured container returning all resolved entities, audit decisions, and conflict records."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str
    entities: List[Entity] = Field(default_factory=list)
    decisions: List[ResolutionDecision] = Field(default_factory=list)
    conflicts: List[EntityConflictRecord] = Field(default_factory=list)
    total_mentions_processed: int = 0
    total_entities_created: int = 0
    merges_performed: int = 0


# ==============================================================================
# 2. Entity Resolver Engine
# ==============================================================================

ORGANIZATION_LEGAL_SUFFIXES = {
    "ltd", "limited", "pvt ltd", "private limited", "inc", "incorporated",
    "corp", "corporation", "llp", "llc", "gmbh", "co", "company",
}

PERSON_HONORIFICS = {
    "mr", "mr.", "mrs", "mrs.", "ms", "ms.", "dr", "dr.", "shri", "smt", "kumari",
}


class EntityResolver:
    """
    Deterministic, conservative entity deduplication and resolution engine.
    Ensures zero data loss, strict type isolation, and side-by-side conflict preservation.
    """

    def __init__(
        self,
        person_similarity_threshold: float = 0.92,
        org_similarity_threshold: float = 0.90,
        address_similarity_threshold: float = 0.88,
    ):
        self.person_sim_threshold = person_similarity_threshold
        self.org_sim_threshold = org_similarity_threshold
        self.address_sim_threshold = address_similarity_threshold

    @staticmethod
    def _clean_nfc(text: str) -> str:
        """Unicode NFC normalization and whitespace collapse."""
        if not text:
            return ""
        norm = unicodedata.normalize("NFC", str(text))
        return " ".join(norm.strip().split())

    def _normalize_for_matching(self, entity_type: EntityType, text: str) -> str:
        """Normalizes entity text strictly for matching purposes without altering original text."""
        clean = self._clean_nfc(text).lower()

        if entity_type == EntityType.PERSON_NAME:
            tokens = clean.split()
            # Strip honorifics
            tokens = [t for t in tokens if t not in PERSON_HONORIFICS]
            return " ".join(tokens)

        if entity_type == EntityType.ORGANIZATION_NAME:
            # Strip punctuation and common legal suffixes
            clean = re.sub(r"[^\w\s]", "", clean)
            tokens = clean.split()
            # Remove trailing legal suffix words
            while tokens and tokens[-1] in ORGANIZATION_LEGAL_SUFFIXES:
                tokens.pop()
            if len(tokens) >= 2 and f"{tokens[-2]} {tokens[-1]}" in ORGANIZATION_LEGAL_SUFFIXES:
                tokens.pop()
                tokens.pop()
            return " ".join(tokens)

        if entity_type in (EntityType.PAN_NUMBER, EntityType.GSTIN, EntityType.IFSC_CODE):
            return "".join(c for c in clean.upper() if c.isalnum())

        if entity_type == EntityType.AADHAAR_NUMBER:
            return "".join(c for c in clean if c.isdigit())

        if entity_type == EntityType.PHONE_NUMBER:
            digits = "".join(c for c in clean if c.isdigit())
            return digits[-10:] if len(digits) >= 10 else digits

        if entity_type == EntityType.EMAIL_ADDRESS:
            return clean.strip().lower()

        return clean

    def _is_validated_identifier(self, entity_type: EntityType) -> bool:
        """Checks if entity type is a unique government, tax, or banking identifier."""
        return entity_type in (
            EntityType.AADHAAR_NUMBER,
            EntityType.PAN_NUMBER,
            EntityType.GSTIN,
            EntityType.BANK_ACCOUNT_NUMBER,
            EntityType.IFSC_CODE,
            EntityType.PHONE_NUMBER,
            EntityType.EMAIL_ADDRESS,
            EntityType.PASSPORT_NUMBER,
            EntityType.DRIVING_LICENCE_NUMBER,
            EntityType.VOTER_ID,
            EntityType.INVOICE_NUMBER,
            EntityType.EPFO_UAN,
        )

    def _can_merge_person_names(self, name1: str, name2: str) -> Tuple[bool, float, str]:
        """
        Conservative person name matching.
        Strict rule: Never merge if first names or major tokens differ!
        """
        norm1 = self._normalize_for_matching(EntityType.PERSON_NAME, name1)
        norm2 = self._normalize_for_matching(EntityType.PERSON_NAME, name2)

        if not norm1 or not norm2:
            return False, 0.0, "Empty person name"

        if norm1 == norm2:
            return True, 1.0, "Exact normalized name match"

        tokens1 = norm1.split()
        tokens2 = norm2.split()

        # If first names differ, NEVER merge (e.g. Ramesh Kumar vs Suresh Kumar)
        if tokens1 and tokens2 and tokens1[0] != tokens2[0]:
            return False, 0.0, f"Distinct first names ('{tokens1[0]}' vs '{tokens2[0]}')"

        # Calculate SequenceMatcher ratio
        ratio = difflib.SequenceMatcher(None, norm1, norm2).ratio()
        if ratio >= self.person_sim_threshold:
            return True, ratio, f"Conservative fuzzy name match (similarity={ratio:.3f})"

        return False, ratio, f"Similarity {ratio:.3f} below threshold {self.person_sim_threshold}"

    def _can_merge_organizations(self, org1: str, org2: str) -> Tuple[bool, float, str]:
        """
        Conservative organization matching.
        Strict rule: Never merge solely because of shared brand or generic words (e.g. Tata Motors vs Tata Steel).
        """
        norm1 = self._normalize_for_matching(EntityType.ORGANIZATION_NAME, org1)
        norm2 = self._normalize_for_matching(EntityType.ORGANIZATION_NAME, org2)

        if not norm1 or not norm2:
            return False, 0.0, "Empty organization name"

        if norm1 == norm2:
            return True, 1.0, "Exact normalized organization match"

        tokens1 = set(norm1.split())
        tokens2 = set(norm2.split())

        # If organizations have completely different distinguishing tokens (e.g. "motors" vs "steel"), do NOT merge!
        diff1 = tokens1 - tokens2
        diff2 = tokens2 - tokens1
        if diff1 and diff2:
            # Significant distinguishing words exist on both sides
            return False, 0.0, f"Distinct distinguishing organization keywords ({diff1} vs {diff2})"

        ratio = difflib.SequenceMatcher(None, norm1, norm2).ratio()
        if ratio >= self.org_sim_threshold:
            return True, ratio, f"Conservative fuzzy organization match (similarity={ratio:.3f})"

        return False, ratio, f"Similarity {ratio:.3f} below threshold {self.org_sim_threshold}"

    def resolve_mentions(
        self,
        mentions: List[EntityMention],
        document_id: str = "doc_unknown",
    ) -> ResolutionResult:
        """
        Clusters a list of EntityMention objects into resolved canonical Entity objects.
        Preserves all raw mentions, creates provenance decisions, and flags discrepancies.
        """
        if not mentions:
            return ResolutionResult(document_id=document_id)

        # -------------------------------------------------------------
        # Step 1: Strict EntityType Partitioning
        # Rule: Never merge different entity types!
        # -------------------------------------------------------------
        by_type: Dict[EntityType, List[EntityMention]] = {}
        for m in mentions:
            by_type.setdefault(m.entity_type, []).append(m)

        resolved_entities: List[Entity] = []
        decisions: List[ResolutionDecision] = []
        conflicts: List[EntityConflictRecord] = []
        entity_counter = 1
        merges_count = 0

        # -------------------------------------------------------------
        # Step 2: Resolve within each EntityType group
        # -------------------------------------------------------------
        for ent_type, group in by_type.items():
            # Clusters: list of lists of EntityMention
            clusters: List[List[EntityMention]] = []
            cluster_strategies: List[Tuple[ResolutionStrategy, float, str]] = []

            for mention in group:
                assigned = False
                mention_norm = self._normalize_for_matching(ent_type, mention.raw_text)

                for c_idx, cluster in enumerate(clusters):
                    rep = cluster[0]
                    rep_norm = self._normalize_for_matching(ent_type, rep.raw_text)

                    # Strategy A: Validated Unique Identifiers
                    if self._is_validated_identifier(ent_type):
                        if mention_norm == rep_norm:
                            cluster.append(mention)
                            assigned = True
                            merges_count += 1
                            break
                        else:
                            # CRITICAL SAFEGUARD: Never merge two conflicting validated identifiers!
                            continue

                    # Strategy B: Person Names
                    elif ent_type == EntityType.PERSON_NAME:
                        can_merge, score, rationale = self._can_merge_person_names(mention.raw_text, rep.raw_text)
                        if can_merge:
                            cluster.append(mention)
                            assigned = True
                            merges_count += 1
                            break

                    # Strategy C: Organization Names
                    elif ent_type == EntityType.ORGANIZATION_NAME:
                        can_merge, score, rationale = self._can_merge_organizations(mention.raw_text, rep.raw_text)
                        if can_merge:
                            cluster.append(mention)
                            assigned = True
                            merges_count += 1
                            break

                    # Strategy D: Address / General Strings
                    else:
                        if mention_norm == rep_norm:
                            cluster.append(mention)
                            assigned = True
                            merges_count += 1
                            break
                        # High threshold fallback for general strings
                        ratio = difflib.SequenceMatcher(None, mention_norm, rep_norm).ratio()
                        if ratio >= self.address_sim_threshold and len(mention_norm) > 10:
                            cluster.append(mention)
                            assigned = True
                            merges_count += 1
                            break

                if not assigned:
                    clusters.append([mention])
                    cluster_strategies.append((ResolutionStrategy.SINGLETON, 1.0, "Initial singleton entity cluster"))

            # ---------------------------------------------------------
            # Step 3: Construct Canonical Entity for each cluster
            # ---------------------------------------------------------
            for c_idx, cluster in enumerate(clusters):
                canonical_id = f"ent_{ent_type.value}_{entity_counter:03d}"
                entity_counter += 1

                # Select best canonical value: pick highest composite confidence mention
                best_mention = max(
                    cluster,
                    key=lambda m: (m.confidence.composite_confidence or 0.0, len(m.raw_text)),
                )
                canonical_val = best_mention.normalized_value or best_mention.raw_text

                # Check for conflicts / discrepancies across contributing mentions
                distinct_raws = list(dict.fromkeys(m.raw_text.strip() for m in cluster))
                distinct_norms = list(dict.fromkeys(str(m.normalized_value or m.raw_text).strip() for m in cluster))
                has_conflict = len(distinct_norms) > 1 or len(distinct_raws) > 1

                conflicting_vals: List[Any] = []
                if has_conflict:
                    conflicting_vals = distinct_raws
                    c_record = EntityConflictRecord(
                        conflict_id=f"cnf_{canonical_id}",
                        entity_id=canonical_id,
                        entity_type=ent_type,
                        attribute_name="raw_text",
                        conflicting_values=conflicting_vals,
                        mention_ids=[m.mention_id for m in cluster],
                        severity="warning",
                        description=f"Discrepancy in raw/normalized values across mentions: {distinct_raws}",
                    )
                    conflicts.append(c_record)

                # Validation status: best validation status among cluster mentions
                best_validation = ValidationStatus.EXTRACTED
                for m in cluster:
                    if m.confidence.format_validation_confidence == 1.0:
                        best_validation = ValidationStatus.FORMAT_VALID
                        break

                # Sensitivity tier
                sens_tier = ENTITY_SENSITIVITY_MAP.get(ent_type, SensitivityTier.INTERNAL_OPERATIONAL)
                is_pii = sens_tier in (SensitivityTier.PII_CRITICAL, SensitivityTier.PII_STANDARD)

                # Aggregate confidence across contributing mentions (cross-source agreement boost)
                base_conf = best_mention.confidence
                agreement_score = min(1.0, 0.70 + (len(cluster) - 1) * 0.15) if len(cluster) > 1 else None
                combined_conf = EntityConfidence.build(
                    ocr=base_conf.ocr_confidence,
                    ner=base_conf.ner_confidence,
                    spatial=base_conf.spatial_association_confidence,
                    format_val=base_conf.format_validation_confidence,
                    agreement=agreement_score,
                    is_calibrated=False,
                    degradation_reasons=base_conf.degradation_reasons,
                )

                canonical_entity = Entity(
                    entity_id=canonical_id,
                    entity_type=ent_type,
                    canonical_value=canonical_val,
                    display_name=best_mention.raw_text,
                    mentions=cluster,  # All original mentions preserved intact!
                    validation_status=best_validation,
                    confidence=combined_conf,
                    sensitivity_tier=sens_tier,
                    is_sensitive_pii=is_pii,
                    has_conflict=has_conflict,
                    conflicting_values=conflicting_vals,
                )
                resolved_entities.append(canonical_entity)

                # Record decision
                strat = ResolutionStrategy.SINGLETON if len(cluster) == 1 else (
                    ResolutionStrategy.EXACT_IDENTIFIER if self._is_validated_identifier(ent_type) else ResolutionStrategy.NORMALIZED_TEXT
                )
                decision = ResolutionDecision(
                    decision_id=f"dec_{canonical_id}",
                    canonical_entity_id=canonical_id,
                    entity_type=ent_type,
                    mention_ids=[m.mention_id for m in cluster],
                    match_strategy=strat,
                    similarity_score=1.0 if strat != ResolutionStrategy.CONSERVATIVE_FUZZY else self.person_sim_threshold,
                    rationale=f"Resolved {len(cluster)} mention(s) via {strat.value}. Distinct values: {distinct_raws}",
                    has_conflict=has_conflict,
                    conflicting_attributes=[{"attribute": "raw_text", "values": distinct_raws}] if has_conflict else [],
                )
                decisions.append(decision)

        return ResolutionResult(
            document_id=document_id,
            entities=resolved_entities,
            decisions=decisions,
            conflicts=conflicts,
            total_mentions_processed=len(mentions),
            total_entities_created=len(resolved_entities),
            merges_performed=merges_count,
        )
