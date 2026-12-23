"""
Universal AI Document Intelligence Platform — Entity Domain Models
Defines Pydantic v2 domain schemas for:
  - Entity types, sensitivity tiers, and validation lifecycles
  - Spatial coordinate mapping statuses and provenance audit trails
  - Decomposed and dynamically normalized confidence scoring
  - Entity mentions, canonical entities, relationships, and document envelopes
Strict Invariant:
  Zero silent coordinate substitutions. Non-spatial evidence and unmapped
  coordinates explicitly retain None without fabricating bounding boxes.
"""

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import List, Tuple, Optional, Any, Dict, Union
from pydantic import BaseModel, Field, ConfigDict, field_validator


# ==============================================================================
# 1. Core Enumerations
# ==============================================================================

class SensitivityTier(str, Enum):
    """Data sensitivity classification for DPDP compliance and privacy protection."""
    PII_CRITICAL = "pii_critical"              # Strict access control, mandatory masking (Aadhaar, Passport, DL, Medical)
    PII_STANDARD = "pii_standard"              # Personal identity data (Name, PAN, Phone, Email, DOB)
    COMMERCIAL_CONFIDENTIAL = "commercial_confidential" # Commercial financial data (Invoice totals, Tax amounts, Pricing)
    INTERNAL_OPERATIONAL = "internal_operational"       # Operational references (Invoice numbers, Dates, HSN codes)
    PUBLIC = "public"                          # Non-sensitive or public reference information (Org name, State, Country)


class CoordinateMappingStatus(str, Enum):
    """
    Mathematical provenance of original document coordinate back-projection.
    Never silently assumes identity coordinates after a failed or unrecorded transform.
    """
    EXACT_INVERTED = "exact_inverted"          # Valid inverse transformation stack successfully traversed
    IDENTITY_PRISTINE = "identity_pristine"    # Original image underwent zero spatial transformations (1:1 spatial correspondence)
    UNTRANSFORMED_FALLBACK = "untransformed_fallback" # Transformations occurred but mapper was detached/failed; original bbox is unverified
    NOT_MAPPED = "not_mapped"                  # Non-spatial evidence or coordinate mapping was not performed


class ValidationStatus(str, Enum):
    """Validation lifecycle states for extracted and resolved entities."""
    EXTRACTED = "extracted"                    # Raw token extraction, unvalidated
    NORMALIZED = "normalized"                  # Standardized canonical format (ISO date, Decimal amount, E.164 phone)
    FORMAT_VALID = "format_valid"              # Matches domain regex and syntax grammar
    CHECKSUM_VERIFIED = "checksum_verified"    # Passes mathematical check-digit algorithm (Verhoeff for Aadhaar, Mod-36 for GSTIN)
    IDENTITY_VERIFIED = "identity_verified"    # Cryptographically or biometrically authenticated (Never claimed by offline OCR)
    CONFLICTING = "conflicting"                # Conflicting values exist across mentions or multi-page documents
    NEEDS_REVIEW = "needs_review"              # Below confidence threshold, ambiguous mark, or degraded coordinate mapping


class RelationType(str, Enum):
    """Uniform semantic relationship directionality: Source -> Target."""
    # Transactional & Commercial
    BILLED_TO = "billed_to"                    # Invoice -> Customer (Person / Org)
    SHIPPED_TO = "shipped_to"                  # Invoice -> Address
    CONTAINS_LINE_ITEM = "contains_line_item"  # Invoice -> Line Item
    HELD_BY = "held_by"                        # Bank Account -> Person / Org
    DOCUMENT_OF = "document_of"                # Identity Document -> Person
    HAS_ADDRESS = "has_address"                # Person / Org -> Address
    HAS_IDENTIFIER = "has_identifier"          # Person / Org -> PAN / Aadhaar / GSTIN
    ASSOCIATED_WITH = "associated_with"        # General associative relationship

    # Visual Evidence Presence (Decoupled from Authentication)
    HAS_SIGNATURE = "has_signature"            # Document / Form -> Signature Evidence Proposal
    HAS_STAMP = "has_stamp"                    # Document / Form -> Stamp / Seal Evidence Proposal
    HAS_PHOTO = "has_photo"                    # Document / Form -> Biometric Photo Evidence Proposal

    # Cryptographic / Digital Authentication Only
    AUTHENTICATED_BY = "authenticated_by"      # Document -> Verified PKI Digital Certificate / eSign


class EntityType(str, Enum):
    """Universal document intelligence entity registry."""
    # Personal & Identity
    PERSON_NAME = "person_name"
    FATHER_NAME = "father_name"
    SPOUSE_NAME = "spouse_name"
    DOB = "date_of_birth"
    GENDER = "gender"
    NATIONALITY = "nationality"
    MARITAL_STATUS = "marital_status"

    # Government & Regulatory Identifiers
    AADHAAR_NUMBER = "aadhaar_number"
    PAN_NUMBER = "pan_number"
    PASSPORT_NUMBER = "passport_number"
    DRIVING_LICENCE_NUMBER = "driving_licence_number"
    VOTER_ID = "voter_id"
    EPFO_UAN = "epfo_uan"

    # Contact & Location
    ADDRESS_FULL = "address_full"
    ADDRESS_LINE = "address_line"
    CITY = "city"
    STATE = "state"
    PINCODE = "pincode"
    COUNTRY = "country"
    PHONE_NUMBER = "phone_number"
    EMAIL_ADDRESS = "email_address"

    # Commercial & Financial
    ORGANIZATION_NAME = "organization_name"
    GSTIN = "gstin"
    INVOICE_NUMBER = "invoice_number"
    INVOICE_DATE = "invoice_date"
    DUE_DATE = "due_date"
    PURCHASE_ORDER_NUMBER = "purchase_order_number"
    CURRENCY = "currency"
    SUBTOTAL_AMOUNT = "subtotal_amount"
    TAX_AMOUNT = "tax_amount"
    CGST_AMOUNT = "cgst_amount"
    SGST_AMOUNT = "sgst_amount"
    IGST_AMOUNT = "igst_amount"
    TOTAL_AMOUNT = "total_amount"
    DISCOUNT_AMOUNT = "discount_amount"
    SALARY_AMOUNT = "salary_amount"
    LINE_ITEM_DESCRIPTION = "line_item_description"
    LINE_ITEM_QUANTITY = "line_item_quantity"
    LINE_ITEM_UNIT_PRICE = "line_item_unit_price"
    LINE_ITEM_TOTAL = "line_item_total"
    HSN_SAC_CODE = "hsn_sac_code"

    # Banking
    BANK_NAME = "bank_name"
    BANK_ACCOUNT_NUMBER = "bank_account_number"
    IFSC_CODE = "ifsc_code"
    MICR_CODE = "micr_code"
    BRANCH_NAME = "branch_name"

    # Medical & Healthcare
    MEDICAL_CONDITION = "medical_condition"
    DIAGNOSIS = "diagnosis"
    PRESCRIPTION_MEDICATION = "prescription_medication"
    HOSPITAL_NAME = "hospital_name"
    ADMISSION_DATE = "admission_date"
    DISCHARGE_DATE = "discharge_date"

    # Visual Evidence & Mark Types
    SIGNATURE_PRESENCE = "signature_presence"
    STAMP_PRESENCE = "stamp_presence"
    PHOTO_PRESENCE = "photo_presence"
    OMR_MARK = "omr_mark"

    # Generic Fallback
    CUSTOM_FIELD = "custom_field"


# ==============================================================================
# 2. Sensitivity Classification Registry & Masking Engine
# ==============================================================================

ENTITY_SENSITIVITY_MAP: Dict[EntityType, SensitivityTier] = {
    # PII Critical
    EntityType.AADHAAR_NUMBER: SensitivityTier.PII_CRITICAL,
    EntityType.PASSPORT_NUMBER: SensitivityTier.PII_CRITICAL,
    EntityType.DRIVING_LICENCE_NUMBER: SensitivityTier.PII_CRITICAL,
    EntityType.BANK_ACCOUNT_NUMBER: SensitivityTier.PII_CRITICAL,
    EntityType.SALARY_AMOUNT: SensitivityTier.PII_CRITICAL,
    EntityType.MEDICAL_CONDITION: SensitivityTier.PII_CRITICAL,
    EntityType.DIAGNOSIS: SensitivityTier.PII_CRITICAL,
    EntityType.PRESCRIPTION_MEDICATION: SensitivityTier.PII_CRITICAL,

    # PII Standard
    EntityType.PERSON_NAME: SensitivityTier.PII_STANDARD,
    EntityType.FATHER_NAME: SensitivityTier.PII_STANDARD,
    EntityType.SPOUSE_NAME: SensitivityTier.PII_STANDARD,
    EntityType.DOB: SensitivityTier.PII_STANDARD,
    EntityType.GENDER: SensitivityTier.PII_STANDARD,
    EntityType.PAN_NUMBER: SensitivityTier.PII_STANDARD,
    EntityType.VOTER_ID: SensitivityTier.PII_STANDARD,
    EntityType.EPFO_UAN: SensitivityTier.PII_STANDARD,
    EntityType.PHONE_NUMBER: SensitivityTier.PII_STANDARD,
    EntityType.EMAIL_ADDRESS: SensitivityTier.PII_STANDARD,
    EntityType.ADDRESS_FULL: SensitivityTier.PII_STANDARD,
    EntityType.ADDRESS_LINE: SensitivityTier.PII_STANDARD,

    # Commercial Confidential
    EntityType.SUBTOTAL_AMOUNT: SensitivityTier.COMMERCIAL_CONFIDENTIAL,
    EntityType.TAX_AMOUNT: SensitivityTier.COMMERCIAL_CONFIDENTIAL,
    EntityType.CGST_AMOUNT: SensitivityTier.COMMERCIAL_CONFIDENTIAL,
    EntityType.SGST_AMOUNT: SensitivityTier.COMMERCIAL_CONFIDENTIAL,
    EntityType.IGST_AMOUNT: SensitivityTier.COMMERCIAL_CONFIDENTIAL,
    EntityType.TOTAL_AMOUNT: SensitivityTier.COMMERCIAL_CONFIDENTIAL,
    EntityType.DISCOUNT_AMOUNT: SensitivityTier.COMMERCIAL_CONFIDENTIAL,
    EntityType.LINE_ITEM_UNIT_PRICE: SensitivityTier.COMMERCIAL_CONFIDENTIAL,
    EntityType.LINE_ITEM_TOTAL: SensitivityTier.COMMERCIAL_CONFIDENTIAL,
    EntityType.BANK_NAME: SensitivityTier.COMMERCIAL_CONFIDENTIAL,
    EntityType.IFSC_CODE: SensitivityTier.COMMERCIAL_CONFIDENTIAL,
    EntityType.MICR_CODE: SensitivityTier.COMMERCIAL_CONFIDENTIAL,

    # Internal Operational
    EntityType.INVOICE_NUMBER: SensitivityTier.INTERNAL_OPERATIONAL,
    EntityType.INVOICE_DATE: SensitivityTier.INTERNAL_OPERATIONAL,
    EntityType.DUE_DATE: SensitivityTier.INTERNAL_OPERATIONAL,
    EntityType.PURCHASE_ORDER_NUMBER: SensitivityTier.INTERNAL_OPERATIONAL,
    EntityType.GSTIN: SensitivityTier.INTERNAL_OPERATIONAL,
    EntityType.LINE_ITEM_DESCRIPTION: SensitivityTier.INTERNAL_OPERATIONAL,
    EntityType.LINE_ITEM_QUANTITY: SensitivityTier.INTERNAL_OPERATIONAL,
    EntityType.HSN_SAC_CODE: SensitivityTier.INTERNAL_OPERATIONAL,
    EntityType.SIGNATURE_PRESENCE: SensitivityTier.INTERNAL_OPERATIONAL,
    EntityType.STAMP_PRESENCE: SensitivityTier.INTERNAL_OPERATIONAL,
    EntityType.PHOTO_PRESENCE: SensitivityTier.INTERNAL_OPERATIONAL,
    EntityType.OMR_MARK: SensitivityTier.INTERNAL_OPERATIONAL,
    EntityType.CUSTOM_FIELD: SensitivityTier.INTERNAL_OPERATIONAL,

    # Public
    EntityType.ORGANIZATION_NAME: SensitivityTier.PUBLIC,
    EntityType.CITY: SensitivityTier.PUBLIC,
    EntityType.STATE: SensitivityTier.PUBLIC,
    EntityType.PINCODE: SensitivityTier.PUBLIC,
    EntityType.COUNTRY: SensitivityTier.PUBLIC,
    EntityType.CURRENCY: SensitivityTier.PUBLIC,
    EntityType.NATIONALITY: SensitivityTier.PUBLIC,
    EntityType.MARITAL_STATUS: SensitivityTier.PUBLIC,
    EntityType.BRANCH_NAME: SensitivityTier.PUBLIC,
    EntityType.HOSPITAL_NAME: SensitivityTier.PUBLIC,
    EntityType.ADMISSION_DATE: SensitivityTier.PUBLIC,
    EntityType.DISCHARGE_DATE: SensitivityTier.PUBLIC,
}


def mask_sensitive_value(entity_type: EntityType, value: str) -> str:
    """
    Mask sensitive PII and commercial confidential values for diagnostic logging.
    Strictly avoids exposing full Aadhaar, PAN, Bank Accounts, or Medical notes.
    """
    if not value:
        return ""
    clean = str(value).strip()

    if entity_type == EntityType.AADHAAR_NUMBER:
        digits = "".join(c for c in clean if c.isdigit())
        if len(digits) >= 4:
            return f"XXXXXXXX{digits[-4:]}"
        return "XXXXXXXXXXXX"

    if entity_type == EntityType.PAN_NUMBER:
        if len(clean) == 10:
            return f"XXXXX{clean[5:9]}X"
        return "XXXXXXXXXX"

    if entity_type == EntityType.BANK_ACCOUNT_NUMBER:
        digits = "".join(c for c in clean if c.isdigit())
        if len(digits) >= 4:
            return f"XXXXXXXXXX{digits[-4:]}"
        return "XXXXXXXXXXXX"

    if entity_type in (
        EntityType.MEDICAL_CONDITION,
        EntityType.DIAGNOSIS,
        EntityType.PRESCRIPTION_MEDICATION,
    ):
        return "[REDACTED_MEDICAL_CONFIDENTIAL]"

    if entity_type == EntityType.SALARY_AMOUNT:
        return "[REDACTED_SALARY_DATA]"

    if entity_type == EntityType.PASSPORT_NUMBER:
        if len(clean) >= 4:
            return f"{clean[0]}XXXX{clean[-3:]}"
        return "XXXXXXXX"

    return clean


# ==============================================================================
# 3. Confidence & Coordinate Validation Helpers
# ==============================================================================

def validate_optional_bbox(
    v: Optional[Tuple[float, float, float, float]]
) -> Optional[Tuple[float, float, float, float]]:
    """Validates (x, y, w, h) bounding box dimensions when present, permitting None."""
    if v is None:
        return None
    if len(v) != 4:
        raise ValueError(f"Bounding box must be a 4-tuple (x, y, w, h), got {v}")
    x, y, w, h = v
    if w < 0 or h < 0:
        raise ValueError(f"Bounding box width ({w}) and height ({h}) cannot be negative")
    return (round(float(x), 2), round(float(y), 2), round(float(w), 2), round(float(h), 2))


class EntityConfidence(BaseModel):
    """
    Decomposed confidence scoring model.
    Permits individual components to be None without assuming artificial 1.0 defaults.
    Calculates composite score via dynamic weight re-normalization across active components.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    ocr_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    ner_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    spatial_association_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    format_validation_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    cross_source_agreement_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    composite_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    is_calibrated: bool = Field(default=False, description="True only if calibrated via posterior models")
    degradation_reasons: List[str] = Field(default_factory=list)

    @field_validator("composite_confidence")
    @classmethod
    def round_composite(cls, v: Optional[float]) -> Optional[float]:
        return round(v, 4) if v is not None else None

    @classmethod
    def build(
        cls,
        ocr: Optional[float] = None,
        ner: Optional[float] = None,
        spatial: Optional[float] = None,
        format_val: Optional[float] = None,
        agreement: Optional[float] = None,
        is_calibrated: bool = False,
        degradation_reasons: Optional[List[str]] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> "EntityConfidence":
        """
        Dynamically calculates composite confidence by re-normalizing weights
        strictly across present (non-None) confidence components.
        """
        nominal_weights = weights or {
            "ocr": 0.30,
            "ner": 0.25,
            "spatial": 0.20,
            "format_val": 0.15,
            "agreement": 0.10,
        }
        components = {
            "ocr": ocr,
            "ner": ner,
            "spatial": spatial,
            "format_val": format_val,
            "agreement": agreement,
        }
        active_weights = {k: nominal_weights[k] for k, v in components.items() if v is not None}
        total_weight = sum(active_weights.values())

        if total_weight == 0.0:
            composite = None
        else:
            raw_sum = sum(active_weights[k] * components[k] for k in active_weights) # type: ignore
            composite = max(0.0, min(1.0, raw_sum / total_weight))

        # Heuristic rules or spatial proximity are never labeled calibrated without empirical scaling
        calibrated_flag = is_calibrated and (spatial is None) and (ocr is not None)

        return cls(
            ocr_confidence=ocr,
            ner_confidence=ner,
            spatial_association_confidence=spatial,
            format_validation_confidence=format_val,
            cross_source_agreement_score=agreement,
            composite_confidence=composite,
            is_calibrated=calibrated_flag,
            degradation_reasons=degradation_reasons or [],
        )


# ==============================================================================
# 4. Evidence, Mentions & Canonical Entities
# ==============================================================================

class EntityEvidence(BaseModel):
    """
    Immutable provenance record tracking an extracted entity back to raw page artifacts.
    Supports non-spatial evidence where bounding boxes are legitimately None.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    source_document_id: str = Field(..., description="Unique parent document identifier")
    page_number: int = Field(..., ge=1, description="1-based page number")
    raw_text: str = Field(..., description="Verbatim raw text string as extracted by OCR/parser")
    token_indices: List[int] = Field(default_factory=list, description="Word token indices from OCRPageResult")
    table_cell_ref: Optional[Tuple[int, int, int]] = Field(
        default=None, description="(table_idx, row_idx, col_idx) if extracted from table"
    )
    comb_field_ref: Optional[Tuple[str, int]] = Field(
        default=None, description="(field_id, cell_index) if extracted from comb box"
    )
    omr_checkbox_ref: Optional[str] = Field(default=None, description="checkbox_id if extracted from OMR")
    visual_evidence_ref: Optional[str] = Field(default=None, description="evidence_id if from stamp/signature/photo")
    bbox_processed: Optional[Tuple[float, float, float, float]] = Field(
        default=None, description="(x, y, w, h) in 300 DPI preprocessed pixel coordinates"
    )
    bbox_original: Optional[Tuple[float, float, float, float]] = Field(
        default=None, description="(x, y, w, h) in pristine original document pixel coordinates"
    )
    coord_mapping_status: CoordinateMappingStatus = Field(default=CoordinateMappingStatus.NOT_MAPPED)
    mapping_error: Optional[str] = Field(default=None, description="Reason if coordinate inversion was impossible")
    extraction_method: str = Field(default="rule_ner", description="Method/algorithm that performed extraction")

    @field_validator("bbox_processed", "bbox_original")
    @classmethod
    def check_bbox(cls, v: Optional[Tuple[float, float, float, float]]) -> Optional[Tuple[float, float, float, float]]:
        return validate_optional_bbox(v)


class EntityMention(BaseModel):
    """Individual spatial or token mention of an entity on a specific page."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    mention_id: str = Field(..., description="Unique mention identifier")
    entity_type: EntityType
    raw_text: str
    normalized_value: Any = Field(default=None, description="Typed normalized value (Decimal, date, string)")
    confidence: EntityConfidence
    evidence: EntityEvidence


class Entity(BaseModel):
    """Canonical resolved entity aggregating one or more document mentions."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    entity_id: str = Field(..., description="Unique entity identifier (e.g. ent_pan_001)")
    entity_type: EntityType
    canonical_value: Any = Field(..., description="Canonical resolved value")
    display_name: str = Field(..., description="Human-readable label for reporting/UI")
    mentions: List[EntityMention] = Field(default_factory=list, description="All contributing occurrences")
    validation_status: ValidationStatus = Field(default=ValidationStatus.EXTRACTED)
    confidence: EntityConfidence
    sensitivity_tier: SensitivityTier = Field(default=SensitivityTier.INTERNAL_OPERATIONAL)
    is_sensitive_pii: bool = Field(default=False)
    has_conflict: bool = Field(default=False, description="True if discrepancy detected across mentions")
    conflicting_values: List[Any] = Field(default_factory=list, description="Conflicting candidate values preserved")

    def get_masked_display(self) -> str:
        """Returns log-safe masked value if sensitive."""
        if self.is_sensitive_pii:
            return mask_sensitive_value(self.entity_type, str(self.canonical_value))
        return str(self.canonical_value)


class EntityRelationship(BaseModel):
    """Directed relationship edge connecting two entities in the knowledge graph."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    relationship_id: str = Field(..., description="Unique relationship identifier")
    source_entity_id: str = Field(..., description="Subject entity identifier")
    target_entity_id: str = Field(..., description="Object entity identifier")
    relation_type: RelationType
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence: List[EntityEvidence] = Field(default_factory=list)
    has_conflict: bool = Field(default=False)


class ExtractedDocumentEntities(BaseModel):
    """Master container aggregating all extracted entities and relationships for a document packet."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str = Field(..., description="Identifier of the processed document")
    document_family: str = Field(default="unknown_unsupported", description="DocumentClass family name")
    entities: List[Entity] = Field(default_factory=list)
    relationships: List[EntityRelationship] = Field(default_factory=list)
    unassigned_mentions: List[EntityMention] = Field(default_factory=list)
    validation_summary: Dict[str, int] = Field(default_factory=dict)
    has_critical_conflicts: bool = Field(default=False)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
