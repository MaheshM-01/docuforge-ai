# DocuForge AI — Phase 7 Architecture Blueprint
## Document Validation, Business Rules, Cross-Document Reconciliation & Compliance Engine

**Document Identifier:** `DOCUFORGE-ARCH-P7-2026-V2`  
**Target Release:** Phase 7 (Subphases 7A through 7F)  
**Project Root:** `<PROJECT_ROOT>`  
**Runtime:** Python 3.13.13 (`.venv`)  
**Status:** ARCHITECTURE BLUEPRINT & SPECIFICATION (POST-REVIEW CORRECTED — STRICTLY NO RUNTIME IMPLEMENTATION)  
**Upstream Dependencies:** Phase 1 (Ingestion & Quality Gate), Phase 3 (Classification & Packet Separation), Phase 4 (Preprocessing & Coordinate Mapping), Phase 5 (OCR, Tables, Forms, Layout), Phase 6A–6D (Entities, Normalization, Resolution, Knowledge Graph Engine)  
**Downstream Dependents:** Phase 8 (Workflow Orchestration, API Gateway, Export & Integration)

---

## 1. Executive Summary

DocuForge AI has established a robust end-to-end document intelligence pipeline across Phases 1 through 6D. Documents are ingested, quality-assessed, classified, preprocessed with mathematical coordinate inversion, extracted via layout-aware OCR, structured into canonical entities with strict normalization, resolved across pages, and synthesized into a NetworkX directed multigraph (`DocumentKnowledgeGraph`).

**Phase 7** introduces the deterministic analytical layer that transforms extracted facts into trustworthy business intelligence. It answers critical operational questions:
- *Are the extracted field values structurally, syntactically, and mathematically valid?*
- *Do internal transactional figures reconcile according to statutory business rules, accounting principles, and adjustment conventions?*
- *Do cross-document identities, tax identifiers, and addresses across a customer packet corroborate one another, or do they diverge?*
- *What is the objective, auditable compliance decision (`PASS`, `PASS_WITH_WARNINGS`, `FAIL`, `MANUAL_REVIEW`, `INSUFFICIENT_EVIDENCE`), and why?*

### 1.1 Core Engineering Principles

1. **Format Validation $\neq$ Authenticity Verification**: Passing a format regex (e.g. PAN `ABCDE1234F`) or an algorithmic checksum (e.g. Aadhaar Verhoeff $D_8$ or GSTIN Mod-36) confirms internal structural validity only. It **strictly does not** verify identity ownership, government issuance, or physical document authenticity. The system must never label a format check as "identity verified".
2. **Deterministic & Explainable**: Validation and reconciliation must execute deterministically without black-box heuristics or stochastic LLM hallucination. Every validation outcome is linked directly to a versioned rule, a machine-readable diagnostic code, and a human-readable explanation.
3. **Decimal Precision for All Financials**: Floating-point arithmetic (`float`) is strictly prohibited for monetary values, taxes, subtotals, unit pricing, discounts, and accounting adjustments. All financial calculations use Python standard library `decimal.Decimal` with explicit rounding modes (`ROUND_HALF_UP` as standard statutory default) and configurable tolerances.
4. **Legitimate Accounting Adjustments vs Sign Errors**: Financial sign validation is field- and document-specific. Negative amounts, quantities, or adjustments (e.g., Credit Notes, Refunds, Reversals, Trade-in allowances) are recognized as legitimate commercial mechanisms rather than blindly flagged as invalid positive-only violations.
5. **Zero Fabricated Confidence**: The engine never assigns arbitrary `1.0` or synthetic confidence scores to missing, unmapped, or unvalidated fields. Uncalibrated confidence fields remain `None`. Missing evidence yields `INSUFFICIENT_EVIDENCE`, not a synthetic pass or default score.
6. **Conflict Preservation**: Conflicting evidence (e.g. differing dates, mismatching names, or competing invoice totals) is never silently suppressed, averaged, or overwritten by the highest-confidence candidate. All competing values and their evidence are preserved and surfaced for human review.
7. **Strict Tenant and Packet Isolation**: Cross-document reconciliation operates exclusively within explicit packet boundaries (`packet_id`) and tenant scopes (`tenant_id`). Cross-tenant or cross-packet data leakage is physically barred.

```
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                 DOCUFORGE AI — PHASE 7 PIPELINE                                 │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ Upstream Inputs: Phase 6D DocumentKnowledgeGraph + Canonical Entities + Ingestion Quality Gate   │
└──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                               │
                                               ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ PHASE 7B: Field-Level Validation Engine                                                          │
│ • PAN Format & Entity Category Validation    • Aadhaar Verhoeff Checksum (Decoupled from Auth)   │
│ • GSTIN State Code, PAN, & Checksum          • IFSC, Phone (E.164), Email (RFC 5322)             │
│ • Date Gregorian Validity & Ambiguity Checks • Field-Specific Decimal Validity & Mandatory Rules │
└──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                               │ Structured Field Findings
                                               ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ PHASE 7C: Cross-Field Business Rules Engine (Single Document Scope)                              │
│ • Subtotal + Tax - Discount = Total          • Line Items: Σ (Qty × Unit Price - Disc) = Subtotal│
│ • Contextual Accounting Signs (Credit Notes, Refunds, Reversals, Discounts, Return Lines)       │
│ • Intra-state (CGST + SGST) vs Inter-state (IGST) Consistency                                    │
│ • Chronological Sequence (Invoice Date ≤ Due Date, No Future Dates)                              │
└──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                               │ Document Validation Report
                                               ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ PHASE 7D: Cross-Document Reconciliation Engine (Multi-Document Packet Scope)                     │
│ • PAN vs Identity Document Name Matching     • GSTIN vs Business Entity Name / Org PAN           │
│ • Bank Account & IFSC vs Cheque/Invoice      • Cross-Document Address Consistency                │
│ • Duplicate Invoice Detection across Packet  • Multi-Source Conflict Aggregation                │
│ • Supporting Evidence Safeguards (Surname initial ≠ blocker, Name mismatch ≠ fraud)              │
└──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                               │ Packet Reconciliation Matrix
                                               ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ PHASE 7E: Compliance & Decision Engine                                                           │
│ • Explainable Outcomes: PASS | PASS_WITH_WARNINGS | FAIL | MANUAL_REVIEW | INSUFFICIENT_EVIDENCE  │
│ • Configurable Policy Thresholds             • Root-Cause Diagnostic Generation                  │
└──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                               │
                                               ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ PHASE 7F: Audit Trail & Master Validation Orchestration                                          │
│ • Immutable Execution History                • End-to-End Coordinate & Evidence Provenance       │
│ • Resilient Error Isolation & Partial Failure Preservation                                       │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Existing Architecture Compatibility Audit (Phases 1–6D)

The Phase 7 design seamlessly consumes contracts produced across all preceding phases without breaking modifications:

| Phase | Core Artifact / Contract | Phase 7 Integration Touchpoint | Architectural Invariants Preserved |
| :--- | :--- | :--- | :--- |
| **Phase 1: Ingestion** | `DocumentMetadata`, `ImageQualityAssessment`, `QualityVerdict` | Contextual quality gate checking; severe blur or low contrast feeds into `INSUFFICIENT_EVIDENCE` | Cryptographic SHA-256 fingerprinting; file size and page count verification. |
| **Phase 3: Classification** | `DocumentClass`, `PageClass`, `MultiDocumentPacket` | Document-specific mandatory field rules; packet boundary scoping for cross-document reconciliation | 13 discrete document classes (e.g. `INVOICE`, `PAN_CARD`, `AADHAAR_CARD`, `BANK_STATEMENT`). |
| **Phase 4: Preprocessing** | `CoordinateMappingStatus`, `TransformationStack` | Coordinate verification status (`is_coordinate_verified`) carried into validation findings | No synthetic bboxes; degraded mapping flagged as `UNTRANSFORMED_FALLBACK`. |
| **Phase 5: OCR & Extraction** | `ExtractedTable`, `TableCell`, `CombFieldResult`, `OMRMark` | Financial table line items, checkbox states, and character comb sequences validated against business rules | Cell coordinates, row/column indices, and comb bounding boxes retained in finding evidence. |
| **Phase 6B/6C: NLP Entities** | `EntityMention`, `Entity`, `EntityType`, `SensitivityTier`, `EntityConfidence` | Field validation targets normalized canonical values; sensitive PII masked during report rendering | Strict enum alignment across 45+ `EntityType` entries; DPDP-compliant masking. |
| **Phase 6D: Knowledge Graph** | `DocumentKnowledgeGraph`, `GraphNode`, `GraphEdge`, NetworkX `MultiDiGraph` | Graph traversal for semantic relationship validation (`BILLED_TO`, `CONTAINS_LINE_ITEM`, `HELD_BY`) | Multi-edge directional semantics; idempotent node deduplication verified by 216 tests. |

---

## 3. Phase 7A–7F Subphase Scope Breakdown

Phase 7 is organized into six disciplined subphases:

```
  Phase 7A (Blueprint) ──▶ Phase 7B (Field Validation) ──▶ Phase 7C (Business Rules)
                                                                   │
                                                                   ▼
  Phase 7F (Audit & Orch) ◀── Phase 7E (Decision Engine) ◀── Phase 7D (Reconciliation)
```

### 3.1 Subphase Breakdown Table

| Subphase | Title | Scope & Objectives | Key Outputs |
| :--- | :--- | :--- | :--- |
| **7A** | **Validation Architecture & Domain Models** | Author comprehensive engineering blueprint; define all Pydantic v2 domain schemas, enums, error structures, rule engine contracts, and architecture decisions. *Planning only.* | `PHASE_7_ARCHITECTURE_BLUEPRINT.md` |
| **7B** | **Field-Level Validation Engine** | Implement deterministic format and checksum validators for Indian identifiers (PAN, Aadhaar, GSTIN, IFSC), contact info (Phone, Email), dates, and field-specific monetary values. | `validation/field_validators.py`, `tests/test_validation_field.py` |
| **7C** | **Cross-Field Business Rules Engine** | Implement single-document financial consistency rules (subtotal/tax/discount/total reconciliation, line item math, GST split, date sequence, accounting adjustment signs). | `validation/business_rules.py`, `tests/test_validation_business.py` |
| **7D** | **Cross-Document Reconciliation Engine** | Implement multi-document packet reconciliation (identity matching, tax identifier matching, address consistency, duplicate invoice detection, supporting name evidence). | `validation/reconciliation_rules.py`, `tests/test_validation_reconciliation.py` |
| **7E** | **Compliance & Decision Engine** | Implement policy-driven decision aggregation, diagnostic code emission, manual review triggers, and outcome determination. | `validation/decision_engine.py`, `tests/test_validation_decision.py` |
| **7F** | **Audit Trail & Master Orchestration** | Implement master validation services (`DocumentValidationService`, `PacketReconciliationService`), execution audit logs, and partial failure isolation. | `validation/service.py`, `tests/test_validation_service.py` |

---

## 4. Domain Model Specifications

All Phase 7 models are implemented using **Pydantic v2** (`BaseModel`, `Field`, `ConfigDict`, `field_validator`, `field_serializer`) with strict type annotations.

### 4.1 Enumerations

```python
from enum import Enum

class ValidationSeverity(str, Enum):
    """Severity hierarchy for validation findings."""
    CRITICAL = "critical"   # Fatal violation; forces FAIL outcome (e.g. invalid checksum, corrupted total)
    ERROR = "error"         # Severe violation; triggers FAIL or MANUAL_REVIEW depending on policy
    WARNING = "warning"     # Suspicious discrepancy; triggers PASS_WITH_WARNINGS or MANUAL_REVIEW
    INFO = "info"           # Informational observation / supporting evidence; does not degrade compliance outcome

class ValidationStatus(str, Enum):
    """Execution status of an individual rule or validation run."""
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    NOT_APPLICABLE = "not_applicable"
    ERROR_DURING_EXECUTION = "error_during_execution"

class ComplianceVerdict(str, Enum):
    """Final decision emitted by the Compliance Decision Engine."""
    PASS = "pass"
    PASS_WITH_WARNINGS = "pass_with_warnings"
    FAIL = "fail"
    MANUAL_REVIEW = "manual_review"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"

class ReconciliationMatchLevel(str, Enum):
    """Granularity of cross-document entity alignment."""
    EXACT_MATCH = "exact_match"               # Cryptographically or character-for-character identical
    NORMALIZED_MATCH = "normalized_match"     # Identical after canonical normalization (case, spaces, honorifics)
    POSSIBLE_MATCH = "possible_match"         # High-confidence token/phonetic similarity; requires review
    MISMATCH = "mismatch"                     # Explicit discrepancy between authoritative documents
    UNRESOLVED = "unresolved"                 # Missing corroborating evidence in packet

class NodeRegistrationStatus(str, Enum):
    """Explicit lifecycle status for KnowledgeGraphBuilder node registration."""
    ADDED = "added"                                       # Newly registered in graph
    ALREADY_EXISTS_IDENTICAL = "already_exists_identical" # Safe idempotent re-registration (content matches)
    REJECTED_CONFLICT = "rejected_conflict"               # Rejected due to attribute mismatch with existing node
```

### 4.2 Core Models

#### `NodeRegistrationResult`
Encapsulates explicit registration outcomes to prevent caller ambiguity:

```python
from typing import Optional
from pydantic import BaseModel, ConfigDict
from nlp.graph_models import GraphNode, GraphValidationFinding

class NodeRegistrationResult(BaseModel):
    """Explicit return container for KnowledgeGraphBuilder node registration."""
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    status: NodeRegistrationStatus
    registered_node: Optional[GraphNode] = None  # Populated for ADDED and ALREADY_EXISTS_IDENTICAL; None on REJECTED_CONFLICT
    existing_node: Optional[GraphNode] = None    # Populated when node_id already exists in graph
    finding: Optional[GraphValidationFinding] = None # Populated on REJECTED_CONFLICT
```

#### `ValidationFinding`
An immutable structured observation emitted when a rule detects a condition:

```python
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional, List, Dict, Any, Tuple
from pydantic import BaseModel, Field, ConfigDict, field_serializer
from nlp.entity_models import CoordinateMappingStatus, SensitivityTier

class ValidationFinding(BaseModel):
    """Structured, auditable finding generated by validation or reconciliation rules."""
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    finding_id: str = Field(..., description="Unique finding ID (e.g. fnd_doc01_pan_001)")
    rule_id: str = Field(..., description="Stable rule identifier (e.g. RULE_FIELD_PAN_FORMAT)")
    rule_version: str = Field(default="1.0.0", description="Semantic version of evaluated rule")
    severity: ValidationSeverity = Field(..., description="CRITICAL, ERROR, WARNING, or INFO")
    diagnostic_code: str = Field(..., description="Machine-readable code (e.g. ERR_PAN_CATEGORY_MISMATCH)")
    description: str = Field(..., description="Human-readable explanation of discrepancy")
    
    # Target entity & provenance
    target_entity_id: Optional[str] = Field(default=None, description="Affected Entity or GraphNode ID")
    target_field: Optional[str] = Field(default=None, description="Field name (e.g. pan_number, total_amount)")
    source_document_id: str = Field(..., description="Document ID where finding originated")
    page_number: Optional[int] = Field(default=None, description="1-based page number")
    
    # Coordinate safeguards
    bbox_processed: Optional[Tuple[float, float, float, float]] = None
    bbox_original: Optional[Tuple[float, float, float, float]] = None
    coordinate_mapping_status: CoordinateMappingStatus = CoordinateMappingStatus.NOT_MAPPED
    
    # Observed values (pre-masked if sensitive PII)
    raw_value: Optional[str] = Field(default=None, description="Raw extracted string (masked if PII)")
    normalized_value: Optional[Any] = Field(default=None, description="Normalized representation")
    expected_value: Optional[Any] = Field(default=None, description="Expected value or range if applicable")
    
    # Mathematical discrepancy (exact Decimal representation)
    variance: Optional[Decimal] = Field(default=None, description="Numerical discrepancy amount")
    
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_serializer("variance")
    def serialize_variance(self, v: Optional[Decimal], _info) -> Optional[str]:
        """Guarantees Decimal is serialized as exact string, preventing IEEE-754 precision loss."""
        return str(v) if v is not None else None
```

#### `ValidationContext`
Encapsulates runtime environment, configuration parameters, and document metadata:

```python
class ValidationContext(BaseModel):
    """Runtime context passed to all validation rules."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str = Field(..., description="Target document identifier")
    packet_id: Optional[str] = Field(default=None, description="Containing packet identifier")
    tenant_id: Optional[str] = Field(default=None, description="Tenant scope identifier")
    document_class: str = Field(..., description="DocumentClass string from Phase 3")
    image_quality_verdict: Optional[str] = Field(default=None, description="QualityVerdict from Phase 1")
    execution_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Configurable rule parameters (tolerances, registries)")
```

#### `DocumentValidationReport`
Comprehensive validation outcome for a single document:

```python
class DocumentValidationReport(BaseModel):
    """Complete validation assessment for an individual document."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str
    packet_id: Optional[str] = None
    tenant_id: Optional[str] = None
    document_class: str
    verdict: ComplianceVerdict
    
    # Execution metrics
    total_rules_evaluated: int = 0
    passed_rules_count: int = 0
    failed_rules_count: int = 0
    skipped_rules_count: int = 0
    
    # Structured findings
    findings: List[ValidationFinding] = Field(default_factory=list)
    critical_findings_count: int = 0
    error_findings_count: int = 0
    warning_findings_count: int = 0
    info_findings_count: int = 0
    
    # Sub-reports
    field_results: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    business_rule_results: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    
    # Performance & provenance
    execution_time_ms: float = 0.0
    engine_version: str = "7.0.0"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
```

#### `PacketReconciliationReport`
Reconciliation summary across all documents in a multi-document packet:

```python
class PacketReconciliationReport(BaseModel):
    """Cross-document reconciliation assessment across a customer or loan packet."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    packet_id: str
    tenant_id: Optional[str] = None
    verdict: ComplianceVerdict
    
    document_ids: List[str] = Field(default_factory=list)
    document_reports: Dict[str, DocumentValidationReport] = Field(default_factory=dict)
    
    # Cross-document findings
    reconciliation_findings: List[ValidationFinding] = Field(default_factory=list)
    identity_alignment_matrix: Dict[str, Any] = Field(default_factory=dict)
    detected_conflicts: List[Dict[str, Any]] = Field(default_factory=list)
    duplicate_documents_detected: List[Dict[str, Any]] = Field(default_factory=list)
    
    execution_time_ms: float = 0.0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
```

---

## 5. Rule Engine Architecture

### 5.1 Architecture Comparison Matrix

Three design paradigms were evaluated against DocuForge AI requirements:

| Evaluation Criteria | 1. Deterministic Python Registry | 2. Declarative JSON / YAML Rules | 3. Hybrid Architecture (RECOMMENDED) |
| :--- | :--- | :--- | :--- |
| **Execution Speed** | $\approx 0.1\text{ ms}$ / rule (Native bytecode) | $\approx 2.5\text{ ms}$ / rule (Interpreted AST / JSONLogic) | $\approx 0.15\text{ ms}$ / rule (Native execution + param lookup) |
| **Type Safety** | High (Full Pydantic v2 & static typing) | Low (Dynamic string-based typing) | High (Typed rule logic with typed config schema) |
| **Complex Logic Expressiveness** | Unlimited (Verhoeff $D_8$, Mod-36, Graph traversals) | Extremely poor (Requires external custom plugins) | Unlimited in Python + parameters in config |
| **Configurability / Hot-Reload** | Requires code commit or restart | Full dynamic hot-reload | Dynamic reload of thresholds, tolerances, & severity |
| **Testability & Mocking** | Exceptional (Isolated standard unit tests) | Moderate (Requires test fixture engines) | Exceptional (Unit test rules directly with mock configs) |
| **Project Fit** | High | Low | **Optimal** |

### 5.2 Recommended Architecture: Hybrid Rule Engine

The **Hybrid Architecture** is selected. Core algorithmic validation logic is implemented as deterministic, testable Python classes conforming to `BaseRule`. Dynamic business parameters (e.g. monetary tolerances, state code registries, enabled flags, severity overrides) are injected via structured JSON/Pydantic configurations.

```
┌────────────────────────────────────────────────────────────────────────┐
│                      RULE CONFIGURATION (JSON/YAML)                   │
│ • State Code Registry  • Monetary Rounding Policy  • Severity Overrides│
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Injected at Initialization
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        RULE REGISTRY (Singleton)                       │
│ • Dependency Graph DAG  • Tag-based Filtering  • Version Catalog       │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Ordered Rule List
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                         RULE EXECUTION PIPELINE                        │
│ 1. Context Preparation (Document, Quality Gate, Graph)                 │
│ 2. Prerequisite Check (Skip downstream rules if prerequisites fail)    │
│ 3. Isolated Rule Execution (Try/Except error boundary per rule)        │
│ 4. Finding Emission & Finding Deduplication                            │
└────────────────────────────────────────────────────────────────────────┘
```

### 5.3 Base Rule Contract

```python
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any

class BaseValidationRule(ABC):
    """Abstract base class for all deterministic validation rules."""
    
    rule_id: str
    rule_name: str
    description: str
    version: str = "1.0.0"
    default_severity: ValidationSeverity
    target_entity_types: List[str] = []
    prerequisite_rule_ids: List[str] = []

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.severity = ValidationSeverity(
            self.config.get("severity_override", self.default_severity.value)
        )
        self.enabled = self.config.get("enabled", True)

    @abstractmethod
    def evaluate(
        self,
        target: Any,
        context: ValidationContext,
        graph: Optional[Any] = None
    ) -> List[ValidationFinding]:
        """
        Evaluate rule against target entity or document.
        Must never raise uncaught exceptions; errors return a structured finding.
        """
        pass
```

---

## 6. Field-Level Validation Catalogue (Phase 7B)

Field validation rules execute against normalized entity mentions and canonical graph nodes.

### 6.1 Indian Identifiers

#### 1. Permanent Account Number (PAN)
- **Rule ID**: `RULE_FIELD_PAN_SYNTAX`
- **Specification**: 10-character alphanumeric string `^[A-Z]{5}[0-9]{4}[A-Z]{1}$`.
- **Entity Category Check (4th Character)**:
  - `P`: Individual
  - `C`: Company
  - `H`: Hindu Undivided Family (HUF)
  - `F`: Partnership Firm / LLP
  - `A`: Association of Persons (AOP)
  - `T`: Trust
  - `B`: Body of Individuals (BOI)
  - `L`: Local Authority
  - `J`: Artificial Juridical Person
  - `G`: Government Agency
- **Strict Separation of Category Check from Name Matching**:
  The 4th character check validates *structural entity classification compatibility* only (e.g. confirming an individual cardholder does not carry a Company PAN `C`). It is completely independent of character-level string matching against person names.
- **Surname Initial Check (5th Character — Supporting Evidence Only)**:
  When an individual PAN (`P`) is validated alongside an extracted `person_name`, the 5th character is compared against the initial of the person's last name.
  - **Important Invariant**: Due to prevalent Indian naming conventions (e.g., South Indian patronymics without standard surnames, single names, maiden vs married names, and OCR glyph ambiguity like `O` vs `0`), a surname initial mismatch **strictly does not reject the document** and **never accuses fraud**. It is logged exclusively as supporting evidence (`INFO` or `WARN_SURNAME_INITIAL_MISMATCH`) for human review.
- **Mandatory Caveat**: Format validity **strictly does not** verify active NSDL/ITD registration, ownership, or cardholder identity.

#### 2. Aadhaar Number
- **Rule ID**: `RULE_FIELD_AADHAAR_VERHOEFF`
- **Specification**: 12-digit numeric string `^[2-9]{1}[0-9]{11}$` (First digit cannot be `0` or `1`).
- **Mathematical Checksum**: Verhoeff Dihedral Group ($D_8$) check-digit validation.
- **Privacy & Masking Constraint**: Full 12-digit Aadhaar numbers must **never** appear in validation logs, findings, or UI reports. Reports strictly output masked format `XXXXXXXX1234`.
- **Mandatory Caveat**: Passing the Verhoeff checksum **strictly does not** verify UIDAI biometric or demographic issuance.

#### 3. Goods and Services Tax Identification Number (GSTIN)
- **Rule ID**: `RULE_FIELD_GSTIN_STRUCTURE`
- **Specification**: 15-character alphanumeric string:
  $$\underbrace{\text{SS}}_{\text{State Code (01-38, 97, 99)}} \quad \underbrace{\text{AAAAA9999A}}_{\text{Embedded PAN}} \quad \underbrace{\text{E}}_{\text{Entity \# (1-9, A-Z)}} \quad \underbrace{\text{Z}}_{\text{Default 'Z'}} \quad \underbrace{\text{C}}_{\text{Mod-36 Check Digit}}$$
- **Configurable State Code Registry**: Validated against configurable Indian State/UT code registry:
  - Standard States/UTs: `01` through `38` (e.g., `07` Delhi, `27` Maharashtra, `29` Karnataka, `33` Tamil Nadu).
  - Special Jurisdiction Codes: `97` (Other Territory), `99` (Centre Jurisdiction / Specialized Agencies / Embassies).
  - Merged Codes: `26` (Dadra and Nagar Haveli and Daman and Diu merger supported).
- **Embedded PAN Validation**: Chars 3–12 must strictly pass `RULE_FIELD_PAN_SYNTAX`.
- **Checksum Validation**: Character 15 validated using the statutory ISO/IEC 7064 Mod 36, 31 check digit algorithm.

#### 4. Indian Financial System Code (IFSC)
- **Rule ID**: `RULE_FIELD_IFSC_STRUCTURE`
- **Specification**: 11-character alphanumeric string `^[A-Z]{4}0[A-Z0-9]{6}$`.
- **Rules**:
  - First 4 characters: Alphabetic bank code (e.g. `HDFC`, `SBIN`, `ICIC`).
  - 5th character: **Strictly `0`** (reserved for future use).
  - Last 6 characters: Alphanumeric branch identifier.

### 6.2 Contact & Location Validators

- **Phone Number (`RULE_FIELD_PHONE_E164`)**: Normalized to E.164 standard. For Indian numbers: `+91` followed by 10 digits starting with `6`, `7`, `8`, or `9`. Flag invalid lengths, non-numeric characters, or impossible area codes.
- **Email Address (`RULE_FIELD_EMAIL_SYNTAX`)**: RFC 5322 compliant regex. Flags missing `@`, invalid domain extensions, consecutive periods, or illegal characters.
- **PIN Code (`RULE_FIELD_PINCODE_INDIA`)**: 6-digit numeric string `^[1-9]{1}[0-9]{5}$`. First digit represents Postal Region (1–8 for geographic zones, 9 for Army Postal Service).

### 6.3 Dates & Field-Specific Monetary Validity

- **Calendar Validity (`RULE_FIELD_DATE_GREGORIAN`)**: Validates day/month bounds, leap years (February 29th permitted only in valid leap years: e.g. 2024 yes, 2023 no), and non-zero components.
- **Ambiguity Guard**: Dates parsed from ambiguous slash formats (e.g. `05/06/2023`) where DMY vs MDY cannot be resolved deterministically must preserve an `is_ambiguous=True` flag and candidate interpretations `[2023-05-06, 2023-06-05]`. Ambiguous critical dates must emit `WARN_AMBIGUOUS_DATE`.
- **Field-Specific Monetary Validity (`RULE_FIELD_MONETARY_DECIMAL`)**:
  Monetary values are validated strictly using `Decimal` according to context-aware sign policies:
  - Standard Invoice Subtotal/Total: $\ge 0$ (or $> 0$ where non-zero is mandatory).
  - Credit Notes, Refunds, Reversals: Negative values are explicitly permitted and validated as legitimate accounting adjustments.
  - Floating-point representations (`float`) are strictly barred.

---

## 7. Business-Rule Catalogue & Financial Sign Policies (Phase 7C)

Business rules evaluate internal mathematical, chronological, and semantic consistency across multiple fields within a single document.

### 7.1 Field-Specific Financial Sign Policies

Real-world accounting distinguishes between standard forward billing and commercial adjustments (returns, rebates, corrections). Universal positive-only constraints are mathematically incorrect and rejected. The platform enforces the following explicit matrix:

| Financial Field | Standard Invoice / Debit Note | Credit Note / Refund / Reversal | Return Line Item / Trade-in | Policy Violation Finding |
| :--- | :--- | :--- | :--- | :--- |
| **Invoice Subtotal** | $\ge 0$ | $\le 0$ (or signed positive with credit designation) | N/A | `ERR_UNEXPECTED_NEGATIVE_SUBTOTAL` |
| **Invoice Grand Total** | $> 0$ (or $\ge 0$ if nil-rated) | $\le 0$ (negative obligation) or $> 0$ (credit magnitude) | N/A | `ERR_UNEXPECTED_NEGATIVE_TOTAL` |
| **Tax Amounts (CGST, SGST, IGST)** | $\ge 0$ | $\le 0$ (tax reversal / input tax adjustment) | N/A | `WARN_UNEXPECTED_NEGATIVE_TAX` |
| **Discount Amount** | $\ge 0$ (magnitude subtracted in formula) | $\ge 0$ or $\le 0$ depending on credit reversal | N/A | `WARN_NEGATIVE_DISCOUNT` |
| **Line Item Quantity** | $> 0$ | $\le 0$ or $> 0$ | $< 0$ (e.g. $-2\text{ units}$ returned) | `ERR_INVALID_QUANTITY_SIGN` |
| **Unit Price** | $> 0$ ($\ge 0$ for free/promotional item) | $> 0$ (quantity carries negative sign) | $> 0$ (quantity carries negative sign) | `WARN_NEGATIVE_UNIT_PRICE` |
| **Line Item Total** | $\ge 0$ | $\le 0$ | $\le 0$ ($\text{Qty} \times \text{Unit Price}$) | `ERR_LINE_TOTAL_SIGN_MISMATCH` |

### 7.2 Financial Precision, Rounding & Tolerance Specifications

1. **Currency Precision**:
   - Standard transactional amounts (`total_amount`, `subtotal_amount`, `tax_amount`): 2 decimal places (cents/paise) for INR, USD, EUR.
   - High-precision pricing (`unit_price`): up to 4 decimal places supported for micro-metered goods, commodities, and fuel (e.g., `INR 0.1250 / kWh`).
   - Tax rates: up to 3 decimal places (e.g., `18.0%`, `0.25%` for precious gems).
2. **Rounding Mode**:
   - Statutory Default: `ROUND_HALF_UP` (Indian GST Rule 53 / commercial rounding).
   - Configurable Option: `ROUND_HALF_EVEN` (Banker's rounding for financial ledgers).
   - Binary IEEE-754 floating-point rounding is strictly forbidden.
3. **Configurable Tolerance Policy**:
   - Default Grand Total Tolerance: $\pm 0.05$ currency units (absorbs standard per-line rounding vs total rounding discrepancies).
   - Strict Mode: $\pm 0.01$ currency units.
   - Line Item Aggregation Tolerance: $\pm (0.01 \times N)$ where $N$ is line item count, capped at $\pm 0.10$.
4. **Value State Handling**:
   - **Missing Values**: Mandatory fields missing emit `CRITICAL` finding `ERR_MANDATORY_FIELD_MISSING`. Optional fields (e.g. missing discount) default to `Decimal('0.00')` in math formulas without error.
   - **Invalid Values**: Unparseable strings (e.g. "one thousand" or OCR noise "14O.OO") emit `ERR_MALFORMED_DECIMAL` (`ERROR`), preserving raw text and setting normalized value to `None`. The engine never fabricates `0.00` for corrupted numbers.
   - **Accounting Adjustments**: Legitimate negative adjustments matching document type/nature are accepted and reconciled without error.

### 7.3 Mathematical & Chronological Rules

#### 1. Invoice Grand Total Reconciliation (`RULE_BIZ_INVOICE_TOTAL_MATH`)
- **Forward Invoices**:
  $$\text{Calculated Total} = \text{Subtotal} + \text{Tax Amount} - \text{Discount Amount}$$
- **Credit Notes / Reversals**:
  $$\text{Calculated Total} = \text{Subtotal} + \text{Tax Amount} + \text{Adjustment Amount}$$
- **Discrepancy Check**:
  $$\text{Discrepancy} = |\text{Extracted Total} - \text{Calculated Total}|$$
  Discrepancies exceeding allowable tolerance emit `CRITICAL` finding `ERR_INVOICE_TOTAL_MISMATCH`.

#### 2. Line Item Summation (`RULE_BIZ_LINE_ITEM_SUM`)
- Formula:
  $$\text{Calculated Subtotal} = \sum_{i=1}^{N} \left( \text{Quantity}_i \times \text{Unit Price}_i - \text{Discount}_i \right)$$
- Discrepancy exceeding tolerance emits `ERROR` finding `ERR_LINE_ITEM_SUBTOTAL_MISMATCH`.

#### 3. GST Tax Component Reconciliation (`RULE_BIZ_GST_SPLIT_CONSISTENCY`)
- **Intra-State Transaction** (Supplier State == Customer State):
  $$\text{CGST Amount} == \text{SGST Amount} \quad \text{and} \quad \text{IGST Amount} == 0$$
  $$\text{Total Tax} == \text{CGST} + \text{SGST}$$
- **Inter-State Transaction** (Supplier State != Customer State):
  $$\text{IGST Amount} == \text{Total Tax} \quad \text{and} \quad \text{CGST} == 0 \quad \text{and} \quad \text{SGST} == 0$$
- Inconsistencies emit `WARN_GST_SPLIT_MISMATCH`.

#### 4. Chronological & Operational Consistency
- **Invoice Due Date (`RULE_BIZ_DATE_CHRONOLOGY`)**: $\text{Invoice Date} \le \text{Due Date}$. Discrepancy emits `ERR_DUE_DATE_PRECEDES_INVOICE`.
- **Future Date Guard (`RULE_BIZ_DATE_NO_FUTURE`)**: $\text{Invoice Date} \le \text{Processing Date} + 1\text{ day}$. Discrepancy emits `WARN_FUTURE_DOCUMENT_DATE`.
- **Duplicate Line Items (`RULE_BIZ_DUPLICATE_LINE_ITEM`)**: Flags identical description, quantity, and unit price occurring multiple times without unique item serials.

---

## 8. Cross-Document Reconciliation Design (Phase 7D)

Cross-document reconciliation synthesizes evidence across a **Multi-Document Packet** (`packet_id`). It is strictly forbidden to reconcile across different packets or tenants.

```
┌────────────────────────────────────────────────────────────────────────┐
│                        PACKET CONTEXT: PKT_78910                       │
│                                                                        │
│   ┌─────────────────────┐   ┌─────────────────────┐   ┌────────────┐   │
│   │     PAN Card        │   │    Aadhaar Card     │   │  Invoice   │   │
│   │ Name: "VIKRAM SHARMA│   │ Name: "VIKRAM SHARMA│   │ PAN:       │   │
│   │ PAN:  "ABCPS1234F"  │   │ UID:  "XXXXXXXX1234"│   │"ABCPS1234F"│   │
│   └──────────┬──────────┘   └──────────┬──────────┘   └──────┬─────┘   │
└──────────────┼─────────────────────────┼─────────────────────┼─────────┘
               │                         │                     │
               ▼                         ▼                     ▼
┌────────────────────────────────────────────────────────────────────────┐
│                 RECONCILIATION MATCHING ENGINE                         │
│                                                                        │
│ 1. Exact Identifier Corroboration:                                     │
│    PAN Card (ABCPS1234F) == Invoice PAN (ABCPS1234F)  ──▶ EXACT_MATCH  │
│                                                                        │
│ 2. Name Consistency Across ID Documents:                               │
│    PAN Card Name vs Aadhaar Card Name                 ──▶ EXACT_MATCH  │
│                                                                        │
│ 3. Bank Account & IFSC Reconciliation:                                 │
│    Cancelled Cheque vs Invoice Remittance Info        ──▶ VERIFIED     │
│                                                                        │
│ 4. Cross-Document Address Validation:                                  │
│    Aadhaar Address PIN vs Invoice Delivery PIN        ──▶ CORROBORATED │
└────────────────────────────────────────────────────────────────────────┘
```

### 8.1 Key Cross-Document Reconciliation Rules

| Rule ID | Reconciled Entities | Comparison Logic | Match Levels & Actions |
| :--- | :--- | :--- | :--- |
| `RULE_XDOC_PAN_CORROBORATION` | PAN on ID Card vs PAN on Invoice / Bank Statement | Character-for-character comparison after whitespace stripping | • `EXACT_MATCH`: Corroborated<br>• `MISMATCH`: Emit `CRITICAL` mismatch finding |
| `RULE_XDOC_NAME_SIMILARITY` | Person Name on PAN vs Aadhaar vs Application Form | Multi-token Jaro-Winkler + Levenshtein distance after honorific removal (Mr., Dr., Shri) | • Score $\ge 0.95$: `NORMALIZED_MATCH`<br>• $0.80 \le \text{Score} < 0.95$: `POSSIBLE_MATCH` (`MANUAL_REVIEW`)<br>• Score $< 0.80$: `MISMATCH` (`MANUAL_REVIEW`, not fraud) |
| `RULE_XDOC_GSTIN_PAN_ALIGNMENT` | GSTIN Chars 3–12 vs Organization / Director PAN | Substring comparison of embedded PAN against separate PAN entity | • Match: `EXACT_MATCH`<br>• Mismatch: `ERR_GSTIN_PAN_MISALIGNMENT` |
| `RULE_XDOC_BANK_DETAILS` | Bank Account & IFSC on Invoice vs Bank Statement | Exact string match on account number digits and 11-char IFSC | • Match: Corroborated<br>• Mismatch: `ERR_BANK_REMITTANCE_MISMATCH` |
| `RULE_XDOC_ADDRESS_PINCODE` | PIN code on Aadhaar vs Invoice / CAF Address | Numeric PIN comparison and state consistency check | • Match: Consistent<br>• Mismatch: `WARN_ADDRESS_PIN_MISMATCH` (Does not prove fraud) |
| `RULE_XDOC_DUPLICATE_INVOICE` | Invoice Number + Supplier GSTIN across packet | Composite key `supplier_gstin + invoice_number` collision | • Collision: `CRITICAL` finding `ERR_DUPLICATE_INVOICE_IN_PACKET` |

### 8.2 Identity Matching & Supporting Evidence Safeguards

1. **Name Mismatch Alone Cannot Establish Identity Fraud**:
   Spelling differences, middle name omissions, expanded initials ("K. V. Raman" vs "Kallidaikurichi Venkataraman"), or maiden/married name changes are frequent operational realities. A name mismatch across documents must trigger `MANUAL_REVIEW`, **never** an allegation of identity fraud.
2. **Ambiguous Names Trigger Manual Review or Insufficient Evidence**:
   Single-token names, initials-only entries, or low-quality OCR extractions must never be forced into a match via loose fuzzy thresholds. If ambiguous, the engine emits `MANUAL_REVIEW` or `INSUFFICIENT_EVIDENCE`.
3. **No Silent Selection of "Winner"**:
   If Document A lists DOB as `1985-04-12` and Document B lists DOB as `1985-12-04`, the engine **must not** pick the higher-confidence value as the truth. Both values are registered in `detected_conflicts` with full provenance, and `MANUAL_REVIEW` is triggered.
4. **Ambiguous Dates Remain Ambiguous**:
   If one document contains an ambiguous date `05/06/2023`, it cannot be treated as matching `2023-05-06` or `2023-06-05` with certainty. It is marked as `UNRESOLVED_AMBIGUOUS_CORROBORATION`.
5. **Shared Contact Details Guard**:
   Shared phone numbers or addresses across two customer profiles in a packet **do not** prove shared identity (common in families, corporate shared lines, or authorized representatives).

---

## 9. Compliance & Decision Engine Design (Phase 7E)

The Decision Engine synthesizes all field findings, business rule discrepancies, and cross-document reconciliation results into an explainable outcome.

### 9.1 Decision Outcomes

```
┌────────────────────────────────────────────────────────────────────────┐
│                      COMPLIANCE DECISION OUTCOMES                      │
├───────────────────────┬────────────────────────────────────────────────┤
│ PASS                  │ All mandatory rules executed and passed. Zero  │
│                       │ critical, error, or warning findings.          │
├───────────────────────┼────────────────────────────────────────────────┤
│ PASS_WITH_WARNINGS    │ Zero critical or error findings. One or more   │
│                       │ non-blocking warnings (e.g. minor tax rounding)│
├───────────────────────┼────────────────────────────────────────────────┤
│ FAIL                  │ One or more CRITICAL or ERROR findings present │
│                       │ (e.g. invalid PAN format, corrupted totals).   │
├───────────────────────┼────────────────────────────────────────────────┤
│ MANUAL_REVIEW         │ Discrepancies requiring human judgment         │
│                       │ (e.g. name similarity 0.88, conflicting DOBs). │
├───────────────────────┼────────────────────────────────────────────────┤
│ INSUFFICIENT_EVIDENCE │ Essential evidence missing (e.g. mandatory     │
│                       │ page missing, unreadable quality gate verdict).│
└───────────────────────┴────────────────────────────────────────────────┘
```

### 9.2 Decision Matrix & Truth Table

```
                         CRITICAL Findings > 0?
                                 │
                 ┌───────────────┴───────────────┐
                YES                              NO
                 │                               │
                 ▼                               ▼
               FAIL                     ERROR Findings > 0?
                                                 │
                                 ┌───────────────┴───────────────┐
                                YES                              NO
                                 │                               │
                                 ▼                               ▼
                            FAIL / REVIEW*             Review Triggers > 0?
                        (*policy dependent)                      │
                                                 ┌───────────────┴───────────────┐
                                                YES                              NO
                                                 │                               │
                                                 ▼                               ▼
                                           MANUAL_REVIEW               WARNING Findings > 0?
                                                                                 │
                                                                 ┌───────────────┴───────────────┐
                                                                YES                              NO
                                                                 │                               │
                                                                 ▼                               ▼
                                                        PASS_WITH_WARNINGS              INSUFFICIENT_EVIDENCE?
                                                                                                 │
                                                                                 ┌───────────────┴───────────────┐
                                                                                YES                              NO
                                                                                 │                               │
                                                                                 ▼                               ▼
                                                                        INSUFFICIENT_EVIDENCE                  PASS
```

### 9.3 Manual Review Triggers

The system automatically escalates to `MANUAL_REVIEW` when:
1. Fuzzy name matching score falls in the uncertain window $[0.80, 0.95)$.
2. Conflicting dates of birth or tax identifiers appear across documents in the same packet.
3. Coordinate mapping status on an essential identifier is `UNTRANSFORMED_FALLBACK` with low OCR confidence ($< 0.70$).
4. Upstream Ingestion Quality Gate returned `ESCALATE_MANUAL_REVIEW`.
5. Visual evidence proposals (signatures or stamps) detected on signature pages have low spatial confidence or conflicting locations.

> [!CAUTION]
> **Legal Disclaimer Invariant**: DocuForge AI is an automated document validation and reconciliation analysis engine. Output reports **do not** constitute legal, statutory, or regulatory compliance certification.

---

## 10. Audit Trail & Master Validation Orchestration (Phase 7F)

### 10.1 Provenance Graph Linking

Every emitted `ValidationFinding` maintains full bidirectional traceability:

$$\text{Finding} \longrightarrow \text{Rule (v1.0.0)} \longrightarrow \text{Entity} \longrightarrow \text{Mention} \longrightarrow \text{Page} \longrightarrow \text{Bounding Box} \longrightarrow \text{OCR Token}$$

```
ValidationFinding (fnd_001: ERR_INVOICE_TOTAL_MISMATCH)
   │
   ├── rule_id: "RULE_BIZ_INVOICE_TOTAL_MATH" (v1.0.0)
   ├── source_document_id: "doc_inv_2026_001.pdf"
   ├── page_number: 1
   ├── target_entity_id: "ent_total_001"
   │      │
   │      └── EntityMention (ment_total_001)
   │             ├── raw_text: "Rs. 1,45,000.00"
   │             ├── bbox_processed: (450.0, 720.0, 110.0, 24.0)
   │             ├── bbox_original: (452.1, 718.5, 110.5, 24.2)
   │             ├── coordinate_mapping_status: EXACT_INVERTED
   │             └── source_token_ids: ["tok_page1_842", "tok_page1_843"]
   │
   └── variance: Decimal("5000.00")
```

### 10.2 Master Validation Orchestrators

- **`DocumentValidationService`**: Coordinates single-document validation:
  1. Instantiates `ValidationContext`.
  2. Queries `DocumentKnowledgeGraph` for document root and contained entities.
  3. Executes applicable `BaseValidationRule` instances from the registry.
  4. Evaluates single-document business rules.
  5. Computes document-level `ComplianceVerdict`.
  6. Compiles immutable `DocumentValidationReport`.
- **`PacketReconciliationService`**: Coordinates multi-document packet reconciliation:
  1. Validates all individual documents in packet via `DocumentValidationService`.
  2. Scopes cross-document search within explicit `packet_id` and `tenant_id`.
  3. Traverses cross-document graph edges (`HAS_IDENTIFIER`, `HELD_BY`, `DOCUMENT_OF`).
  4. Runs cross-document reconciliation rules (`RULE_XDOC_*`).
  5. Computes overall packet `ComplianceVerdict`.
  6. Compiles immutable `PacketReconciliationReport`.

---

## 11. Tenant & Packet Isolation Boundaries

```
                 TENANT A BOUNDARY                          TENANT B BOUNDARY
 ┌──────────────────────────────────────────────┐   ┌───────────────────────────────┐
 │                 PACKET 101                   │   │          PACKET 202           │
 │  ┌───────────────┐    ┌──────────────────┐   │   │  ┌─────────────────────────┐  │
 │  │ Document A    │    │ Document B       │   │   │  │ Document X              │  │
 │  │ tenant_id: A  │    │ tenant_id: A     │   │   │  │ tenant_id: B            │  │
 │  │ packet_id: 101│    │ packet_id: 101   │   │   │  │ packet_id: 202          │  │
 │  └───────┬───────┘    └────────┬─────────┘   │   │  └────────────┬────────────┘  │
 │          │                     │             │   │               │               │
 │          ▼                     ▼             │   │               ▼               │
 │   Reconciliation: PERMITTED WITHIN PACKET    │   │ Reconciliation: PERMITTED     │
 └──────────────────────┬───────────────────────┘   └───────────────┬───────────────┘
                        │                                           │
                        ▼                                           ▼
             ═══════════════════════════════════════════════════════════════
                 BLOCKED: CROSS-PACKET / CROSS-TENANT RECONCILIATION
             ═══════════════════════════════════════════════════════════════
```

1. **Physical Packet Isolation**: Reconciliation routines accept a mandatory `packet_id`. Queries to the graph builder or node index are strictly filtered by `packet_id`. Attempting to reconcile entities across differing packet IDs raises `PacketBoundaryViolationError`.
2. **Tenant Isolation**: When `tenant_id` is specified, any entity or document with a differing or missing `tenant_id` is immediately rejected with `TenantMismatchError` and an audit alert is logged.

---

## 12. Error Handling & Partial Failure Resilience

1. **Zero Unhandled Pipeline Crashes**: Individual rule failures (e.g. malformed regex, unexpected `NoneType`, or division by zero) are caught by isolated execution try/except blocks. The engine records a finding with `status=ERROR_DURING_EXECUTION` and diagnostic code `ERR_RULE_EXECUTION_FAILURE`, allowing remaining rules to complete unimpeded.
2. **Malformed Payload Handling**: Payloads with missing mandatory keys or unparseable text in numeric fields do not crash the parser; they emit `ERR_MALFORMED_FIELD_VALUE`.
3. **Graceful Quality Degradation**: If an upstream image failed the quality gate, downstream financial calculations are bypassed with `SKIPPED` status and `INSUFFICIENT_EVIDENCE` verdict.

---

## 13. Proposed Folder & File Structure (Phase 7)

```
<PROJECT_ROOT>\
├── validation/
│   ├── __init__.py                    # Public package exports
│   ├── models.py                      # Phase 7 Pydantic v2 schemas and enums
│   ├── registry.py                    # Hybrid Rule Registry and BaseValidationRule
│   ├── field_validators.py            # Phase 7B: PAN, Aadhaar, GSTIN, IFSC, dates, amounts
│   ├── business_rules.py              # Phase 7C: Invoice math, tax breakdown, line items
│   ├── reconciliation_rules.py        # Phase 7D: Cross-document matching, duplicate checks
│   ├── decision_engine.py             # Phase 7E: Decision policies, thresholds, verdicts
│   ├── service.py                     # Phase 7F: Master Document & Packet services
│   └── config.py                      # State codes, tax rates, tolerances, policy configs
└── tests/
    ├── test_validation_models.py      # Schema serialization & validator tests
    ├── test_validation_field.py       # Unit tests for field validators (7B)
    ├── test_validation_business.py    # Unit tests for business rules (7C)
    ├── test_validation_reconciliation.py # Unit tests for cross-document reconciliation (7D)
    ├── test_validation_decision.py    # Decision engine truth table & policy tests (7E)
    └── test_validation_service.py     # Integration tests for master orchestrators (7F)
```

### 13.1 Module Specification Matrix

| Module | Responsibility | Public Interface | Key Dependencies | Test File |
| :--- | :--- | :--- | :--- | :--- |
| `validation/models.py` | Defines all domain models, findings, contexts, and reports | `ValidationFinding`, `ValidationContext`, `DocumentValidationReport`, `PacketReconciliationReport`, `NodeRegistrationStatus` | Pydantic v2, `nlp.entity_models` | `tests/test_validation_models.py` |
| `validation/registry.py` | Manages rule registration, dependencies, and execution pipeline | `RuleRegistry`, `BaseValidationRule`, `BaseReconciliationRule` | `validation.models` | `tests/test_validation_models.py` |
| `validation/field_validators.py` | Implements deterministic format & checksum checks | `PANValidator`, `AadhaarValidator`, `GSTINValidator`, `IFSCValidator`, `DateValidator` | `validation.registry`, Python stdlib `re`, `datetime` | `tests/test_validation_field.py` |
| `validation/business_rules.py` | Implements single-document financial & transactional math | `InvoiceTotalReconciliationRule`, `GSTSplitConsistencyRule`, `LineItemSumRule` | `decimal.Decimal`, `validation.registry` | `tests/test_validation_business.py` |
| `validation/reconciliation_rules.py`| Implements multi-document corroboration & duplicate checks | `CrossDocPANRule`, `CrossDocNameRule`, `DuplicateInvoiceRule` | `nlp.graph_engine`, `validation.registry` | `tests/test_validation_reconciliation.py`|
| `validation/decision_engine.py` | Evaluates finding severities against policy to emit verdicts | `ComplianceDecisionEngine`, `CompliancePolicyConfig` | `validation.models` | `tests/test_validation_decision.py` |
| `validation/service.py` | Master entrypoint for document & packet validation | `DocumentValidationService`, `PacketReconciliationService` | `nlp.graph_service`, all validation modules | `tests/test_validation_service.py` |

---

## 14. Comprehensive Test Strategy

Phase 7 maintains the platform's uncompromising software quality standard:

### 14.1 Test Categories

1. **Unit Tests (Field Level)**:
   - Exhaustive PAN test matrix: All 10 entity categories (`P`, `C`, `H`, `F`, etc.), valid/invalid formats, invalid length, surname initial mismatch (asserting non-blocking status).
   - Verhoeff $D_8$ algorithm test matrix: Valid Aadhaar numbers, single-digit transpositions, twin errors, numbers starting with `0` or `1`.
   - GSTIN matrix: Valid state codes, special jurisdiction codes (`97`, `99`), merged codes (`26`), invalid codes (`00`, `39`), embedded PAN mismatches, Mod-36 check digit validation.
   - IFSC matrix: Bank code verification, mandatory 5th-character `0` enforcement, invalid lengths.
   - Date edge cases: Leap year (`2024-02-29` pass vs `2023-02-29` fail), month/day bounds (`2023-04-31` fail), ambiguous slash formats (`05/06/2023` preserves candidate list and ambiguity flag).
2. **Unit Tests (Business Math & Accounting Signs)**:
   - High-precision Decimal addition, subtraction, multiplication with rounding edge cases ($0.005$ roundings).
   - Forward invoices vs Credit Notes, Refunds, Reversals, and Return Line Items (negative quantities).
   - Multi-item invoices with discounts and mixed tax rates.
   - CGST/SGST vs IGST state jurisdiction boundary tests.
3. **Integration Tests (Cross-Document)**:
   - Multi-document packets containing complete matching documents (PAN + Aadhaar + Invoice).
   - Injected discrepancy packets (Name spelling difference, differing PANs, duplicate invoices).
   - Assert name similarity in $[0.80, 0.95)$ produces `MANUAL_REVIEW`, not fraud.
   - Strict packet boundary enforcement: Assert attempting cross-packet reconciliation raises error.
   - Strict tenant boundary enforcement: Assert tenant mismatch raises error.
4. **Adversarial & Fault-Tolerance Tests**:
   - Payloads with missing mandatory fields, `None` values, corrupted data types, and astronomical amounts.
   - Malformed bounding box inputs and unmapped coordinate states.
   - Assert validation engine never crashes and produces deterministic reports.

---

## 15. Performance Targets & Empirical Benchmark Methodology

To ensure architectural rigor and avoid unverified claims, performance figures are classified into **Provisional Proposed Targets**, **Benchmark Requirements**, and **Verified Acceptance Criteria**.

### 15.1 Target Classification Matrix

| Metric Scope | Provisional Proposed Target | Benchmark Requirement | Verified Acceptance Criterion Status |
| :--- | :--- | :--- | :--- |
| **Field Validator** | $\le 0.5\text{ ms}$ / field | Must execute under $1.0\text{ ms}$ on 95% of runs | **Pending Phase 7B Benchmark** |
| **Document Validation** (50 rules) | $\le 25\text{ ms}$ / document | Must execute under $50\text{ ms}$ at $p_{95}$ | **Pending Phase 7C Benchmark** |
| **Packet Reconciliation** (10 docs) | $\le 120\text{ ms}$ / packet | Must execute under $250\text{ ms}$ at $p_{95}$ | **Pending Phase 7D/7F Benchmark** |

*Note: No claim of measured performance is made until the empirical benchmark protocol is executed in Phase 7F.*

### 15.2 Empirical Benchmark Protocol Specification

The following methodology must be executed during Phase 7F validation before certifying production readiness:

1. **Hardware & Runtime Environment**:
   - Target Environment: Reference server (min. 4 vCPU, 8 GB RAM, Python 3.13.13, single-threaded execution pinned).
   - Standard OS: Windows 11 / Linux Ubuntu 22.04 LTS.
2. **Test Datasets**:
   - Simple Document: 1-page ID card (10 entities, 12 rules).
   - Complex Commercial Invoice: 10-page multi-table invoice (50 line items, 150 entities, 45 rules).
   - Multi-Document Packet: 10 documents (Invoices, PAN, Aadhaar, Cheques, 500 entities, cross-reconciliation graph).
3. **Measurement Harness**:
   - Warm-up Phase: 100 consecutive dry-run iterations to prime Python bytecode and JIT caches.
   - Measurement Phase: 1,000 consecutive runs per document category.
   - Reported Metrics: Median ($p_{50}$), $p_{95}$, $p_{99}$, minimum, maximum latency, and standard deviation.
   - Memory Profiling: Monitored via standard `tracemalloc` and resident set size (RSS) peak delta.
4. **Failure-Path Latency**:
   - Benchmark runs must explicitly measure execution under corrupted inputs (50% rule failure rate) to guarantee exception-handling overhead does not degrade throughput.

---

## 16. Security, PII & Privacy Safeguards (DPDP Alignment)

1. **Mandatory PII Masking**:
   - Aadhaar: Strict masking `XXXXXXXX1234` in all findings, reports, and log records.
   - PAN: Masked as `XXXXX1234X` in standard diagnostic outputs.
   - Bank Account: Masked as `XXXXXXXXXX1234`.
2. **In-Memory Volatility**: Intermediate unmasked values exist only in memory during rule evaluation and are never serialized to unencrypted debug files.
3. **No External Network Leaks**: All validations (Verhoeff, Mod-36, Regex, Math) run purely in-process. Zero external API calls to government or third-party servers.

---

## 17. Known Limitations

To maintain absolute architectural integrity, the following boundaries of Phase 7 are explicitly documented:
1. **No External Live Database Lookups**: Phase 7 validates structure, syntax, and checksums. It does not query live NSDL, UIDAI, GSTN, or MCA databases.
2. **No Physical Security Feature Verification**: Phase 7 does not inspect physical holograms, UV watermarks, or microprinting on physical cards (which requires specialized hardware sensors).
3. **Heuristic Name Variations**: While fuzzy string matching handles common spelling variations and honorifics, severe phonetic mismatches across regional transliterations require human operator confirmation.

---

## 18. Implementation Sequence & Dependencies

```
┌────────────────────────────────────────────────────────────────────────┐
│ Phase 7A: Architecture Blueprint (Current Step — Complete)             │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Authorized by User
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Phase 7B: Field-Level Validation Engine                                │
│ • validation/models.py & config.py                                     │
│ • validation/field_validators.py (PAN, Aadhaar, GSTIN, IFSC, Dates)   │
│ • Unit Tests: tests/test_validation_field.py                           │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Verified & Approved
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Phase 7C: Cross-Field Business Rules Engine                            │
│ • validation/business_rules.py (Invoice math, Tax splits, Dates)       │
│ • Unit Tests: tests/test_validation_business.py                        │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Verified & Approved
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Phase 7D: Cross-Document Reconciliation Engine                         │
│ • validation/reconciliation_rules.py (Packet corroboration, Duplicates)│
│ • Unit Tests: tests/test_validation_reconciliation.py                  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Verified & Approved
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Phase 7E: Compliance & Decision Engine                                 │
│ • validation/decision_engine.py (Outcome truth tables, Policies)       │
│ • Unit Tests: tests/test_validation_decision.py                        │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Verified & Approved
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Phase 7F: Audit Trail & Master Validation Orchestration                │
│ • validation/service.py (Document & Packet Services, Provenance)       │
│ • Benchmark Harness & End-to-End Tests: tests/test_validation_service.py│
└────────────────────────────────────────────────────────────────────────┘
```

---

## 19. Acceptance Criteria per Subphase

| Subphase | Mandatory Acceptance Criteria |
| :--- | :--- |
| **7A** | 1. Blueprint authored in `documentation/PHASE_7_ARCHITECTURE_BLUEPRINT.md` covering all required sections and corrective review decisions.<br>2. Zero runtime code authored.<br>3. Baseline regression suite passes 216/216 tests. |
| **7B** | 1. PAN format and entity category validator tests passing for all 10 entity categories.<br>2. Aadhaar Verhoeff algorithm test passing for valid and invalid numbers; Aadhaar masking enforced.<br>3. GSTIN structure, state code (including 97, 99, 26), and Mod-36 checksum validator tests passing.<br>4. IFSC validator enforcing 5th char '0'.<br>5. Gregorian date and leap-year validation passing; ambiguous dates preserve candidate list.<br>6. Field-specific Decimal monetary validation passing with float prohibition. |
| **7C** | 1. Invoice grand total reconciliation passing within configurable Decimal tolerance ($\pm 0.05$).<br>2. Line item sum matching subtotal.<br>3. Contextual financial sign policies verified for Credit Notes, Refunds, Reversals, and Return Line Items.<br>4. CGST/SGST vs IGST consistency enforced.<br>5. Due date chronology enforced ($Invoice \le Due$).<br>6. Duplicate line items detected. |
| **7D** | 1. Cross-document PAN corroboration passing across packet.<br>2. Fuzzy name matching with configurable thresholds ($0.80$, $0.95$), honorific stripping, and non-fraud manual review triggers.<br>3. GSTIN-PAN alignment verified.<br>4. Bank account and IFSC matching across documents verified.<br>5. Duplicate invoices within packet flagged.<br>6. Strict packet and tenant boundary enforcement verified. |
| **7E** | 1. Decision engine correctly maps findings to `PASS`, `PASS_WITH_WARNINGS`, `FAIL`, `MANUAL_REVIEW`, `INSUFFICIENT_EVIDENCE`.<br>2. Manual review triggers evaluated without silent suppression.<br>3. Configurable policy thresholds supported. |
| **7F** | 1. `DocumentValidationService` successfully runs single-document pipeline and returns `DocumentValidationReport`.<br>2. `PacketReconciliationService` successfully runs multi-document pipeline and returns `PacketReconciliationReport`.<br>3. Complete provenance graph linkage verified.<br>4. Resilient error isolation verified: individual rule errors do not crash the pipeline.<br>5. Empirical benchmark protocol executed; provisional targets verified against requirements.<br>6. All regression tests passing across Phases 1–7. |

---

## 20. Phase 7A Corrective Review & Architecture Decisions

This section records the design decisions and architectural corrections established during the Phase 7A corrective review.

### 20.1 Issue A: Duplicate Node Wrapper Semantics

- **Original Design**:
  In `KnowledgeGraphBuilder`, `add_node(node)` detects duplicate node IDs. If identical, it returns the existing node. If conflicting, it logs a `duplicate_node_id` finding and returns `None`.
  However, in wrapper methods `add_entity_node` and `add_visual_proposal_node`, the code implemented:
  ```python
  res = self.add_node(node)
  return res if res is not None else self.nodes_dict[node.node_id]
  ```
- **Identified Risk**:
  When `add_node` returns `None` (rejection of a conflicting duplicate), the wrapper fell back to returning `self.nodes_dict[node.node_id]`. This returned the **pre-existing conflicting node** to the caller. Callers inspecting the returned `GraphNode` could mistakenly interpret the operation as successful, creating an illusion of successful registration and misassociating downstream relationships with an unintended node.
- **Corrected Design**:
  1. Define explicit registration lifecycle states via `NodeRegistrationStatus` (`ADDED`, `ALREADY_EXISTS_IDENTICAL`, `REJECTED_CONFLICT`).
  2. Encapsulate registration responses in `NodeRegistrationResult` containing `status`, `registered_node` (None on conflict), `existing_node`, and `finding`.
  3. Update `add_entity_node` and `add_visual_proposal_node` so that upon `REJECTED_CONFLICT`, they **strictly do not** return the existing node as if it were the newly registered entity. They return `None` (typed as `Optional[GraphNode]`) or return `NodeRegistrationResult(status=REJECTED_CONFLICT, registered_node=None, ...)`.
- **Reason**:
  Prevents callers from masking rejections or corrupting semantic relationship assignments with mismatched entities.
- **Future Implementation Requirement**:
  During Phase 6D/7 maintenance, refactor `add_entity_node` and `add_visual_proposal_node` in `nlp/graph_engine.py` to return `Optional[GraphNode]` (returning `None` on conflict) or `NodeRegistrationResult`.
- **Required Tests**:
  - Test asserting that calling `add_entity_node` with a conflicting entity returns `None` (or `status=REJECTED_CONFLICT`).
  - Test verifying that caller receives no misleading `GraphNode` representing the rejected entity.
- **Acceptance Criteria**:
  A conflicting duplicate entity is never returned as a successful registration result by any graph builder wrapper.

### 20.2 Issue B: Financial Sign Policies & Accounting Adjustments

- **Original Design**:
  Drafted rules initially assumed universal positive-only numbers (`RULE_FIELD_MONETARY_DECIMAL` asserting positive values and flagging all negative quantities or totals).
- **Identified Risk**:
  Legitimate commercial and accounting documents—such as Credit Notes, Refunds, Accounting Reversals, Trade-in allowances, and Return Line Items—frequently and legitimately contain negative quantities (e.g. returned units), negative subtotals, negative tax adjustments, and negative totals. A universal positive rule causes massive false-positive failures on legitimate accounting packets.
- **Corrected Design**:
  Adopt field- and document-specific sign policies (Section 7.1):
  1. Standard Invoices: Subtotal $\ge 0$, Total $> 0$, Tax $\ge 0$, Quantity $> 0$, Unit Price $> 0$.
  2. Credit Notes & Reversals: Subtotal $\le 0$, Total $\le 0$ (or signed positive with credit designation), Tax $\le 0$, Quantities $\le 0$ or $> 0$.
  3. Return Line Items: Quantities $< 0$ permitted on mixed invoices; line item total calculated as $\text{Qty} \times \text{Unit Price} < 0$.
  4. Discounts: Positive magnitude subtracted in standard billing formulas; negative sign handled contextually.
  5. Mandatory Decimal typing with `ROUND_HALF_UP` statutory rounding; tolerances configurable ($\pm 0.05$ default).
- **Reason**:
  Maintains mathematical and commercial truth without corrupting accounting reality.
- **Future Implementation Requirement**:
  Implement context-aware rules in `validation/field_validators.py` and `validation/business_rules.py` parameterized by `document_class` and line item types.
- **Required Tests**:
  - Unit tests for standard positive invoices.
  - Unit tests for Credit Notes with negative grand totals.
  - Unit tests for invoices with return line items (negative quantity, negative line total).
  - Unit tests verifying unparseable text emits `ERR_MALFORMED_DECIMAL` without crashing.
- **Acceptance Criteria**:
  Legitimate negative accounting adjustments pass validation without false-positive errors; arbitrary negative values on standard forward invoices are flagged.

### 20.3 Issue C: PAN & Identity Name Matching Safeguards

- **Original Design**:
  PAN validation and cross-document name matching did not sufficiently decouple structural checks from character-level matching, risking severe false-positive fraud flags on surname initial mismatches.
- **Identified Risk**:
  In India, naming conventions (South Indian patronymics, expanded initials, single names, married names) mean the 5th character of a PAN often does not match the first letter of an extracted surname. Furthermore, OCR noise or minor spelling differences (e.g., "Mohammad" vs "Mohammed") can cause name mismatches. Treating surname mismatches or string variations as evidence of fraud is legally hazardous and technically invalid.
- **Corrected Design**:
  1. **Strict Decoupling**: The 4th character (entity category `P`, `C`, `H`, etc.) validates structural entity classification only and is evaluated independently of name strings.
  2. **Supporting Evidence Invariant**: The 5th character (surname initial) is evaluated strictly as **supporting evidence** (`INFO` or `WARN_SURNAME_INITIAL_MISMATCH`). A mismatch never causes a `CRITICAL` rejection and never implies fraud.
  3. **Name Mismatch Policy**: Cross-document name differences emit `MANUAL_REVIEW`, **never** an allegation of fraud or identity theft.
  4. **Ambiguous Names**: Low-confidence or single-token names trigger `MANUAL_REVIEW` or `INSUFFICIENT_EVIDENCE`.
  5. **Preservation**: Original strings, OCR bounding boxes, and mapping statuses are preserved alongside normalized tokens.
- **Reason**:
  Prevents erroneous fraud accusations while maintaining strict compliance integrity.
- **Future Implementation Requirement**:
  Implement `RULE_FIELD_PAN_SYNTAX` and `RULE_XDOC_NAME_SIMILARITY` in Phase 7B and 7D with explicit non-blocking severity on surname initial mismatches.
- **Required Tests**:
  - PAN test where 5th character initial differs from extracted name surname, asserting severity is `INFO` or `WARN` (never `CRITICAL`).
  - Cross-document name matching test with score $0.85$ asserting verdict is `MANUAL_REVIEW`.
- **Acceptance Criteria**:
  Name variations or surname initial mismatches never trigger automated `FAIL` verdicts or fraud flags.

### 20.4 Issue D: Performance Acceptance Criteria & Empirical Benchmark Methodology

- **Original Design**:
  Preliminary performance targets ($0.5\text{ ms}$/field, $25\text{ ms}$/document, $120\text{ ms}$/packet) were stated as absolute execution budgets.
- **Identified Risk**:
  Stating unmeasured performance as hard acceptance criteria violates platform empirical verification standards. Performance varies significantly across document complexity (1 page vs 50 pages) and execution environments.
- **Corrected Design**:
  1. Reclassify numbers as **Provisional Proposed Targets** and **Benchmark Requirements** (Section 15.1).
  2. Specify a formal **Empirical Benchmark Protocol** (Section 15.2) requiring 100 warm-up runs, 1,000 measurement runs, $p_{50}/p_{95}/p_{99}$ latency metrics, memory profiling with `tracemalloc`, and error-path latency measurements.
- **Reason**:
  Ensures engineering honesty and establishes reproducible benchmarking standards.
- **Future Implementation Requirement**:
  Implement benchmark suite in `tests/test_validation_service.py` to be executed during Phase 7F.
- **Required Tests**:
  - Benchmark test measuring 1,000 iterations and generating structured latency summary.
- **Acceptance Criteria**:
  Production certification is granted only after the empirical benchmark protocol is executed and verified on reference hardware.

### 20.5 Issue E: Additional Architectural Safeguards

- **GSTIN Registry Extensibility**:
  The GSTIN validator must support configurable state registries including special codes `97` (Other Territory) and `99` (Centre Jurisdiction), as well as historical/merged territories (e.g. `26`).
- **Aadhaar Privacy**:
  Full 12-digit Aadhaar numbers must never be stored in plain text or rendered in validation reports. Masked format `XXXXXXXX1234` is enforced at all presentation layers.
- **Date Ambiguity Preservation**:
  Ambiguous dates (e.g. `05/06/2023`) must retain candidate interpretations `[2023-05-06, 2023-06-05]` and `is_ambiguous=True`. The engine must never arbitrarily pick a candidate.
- **Decimal Serialization**:
  All `Decimal` values serialized into JSON reports must serialize as exact strings or exact decimals, preventing IEEE-754 precision loss.
- **Tenant & Packet Boundaries**:
  Reconciliation across different `packet_id` or `tenant_id` scopes is strictly barred and triggers immediate boundary errors.
- **Legal Non-Claims**:
  Reports must carry explicit disclaimers: format and checksum validations do not establish legal issuance, physical authenticity, or regulatory certification.

---

*End of Architecture Blueprint — Phase 7A Corrective Review Complete. Awaiting User Authorization for Phase 7B Implementation.*
