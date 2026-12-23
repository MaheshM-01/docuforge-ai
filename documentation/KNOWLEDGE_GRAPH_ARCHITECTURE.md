# DocuForge AI — Knowledge Graph Architecture & Synthesis Engine (Phase 6D)

## 1. Overview & Architecture

DocuForge AI's Phase 6D Knowledge Graph Engine synthesizes extracted, normalized, and resolved entities into a directed multi-relational semantic graph. It utilizes NetworkX `MultiDiGraph` to support parallel edges between the same node pair while maintaining complete provenance back to raw OCR tokens, bounding boxes, and document packets.

```
                    ┌───────────────────────────────┐
                    │ Raw Mentions & Visual Evidence│
                    └───────────────┬───────────────┘
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │     EntityResolver (6C)       │
                    │ (Conservative Deduplication)  │
                    └───────────────┬───────────────┘
                                    │ Canonical Entities
                                    ▼
                    ┌───────────────────────────────┐
                    │ SemanticRelationshipExtractor │
                    │    (Typed Semantic Edges)     │
                    └───────────────┬───────────────┘
                                    │ Entities + Edges
                                    ▼
                    ┌───────────────────────────────┐
                    │     KnowledgeGraphBuilder     │
                    │    (NetworkX MultiDiGraph)    │
                    ├───────────────────────────────┤
                    │ • Canonical Node Index        │
                    │ • Parallel Multi-Edge Store   │
                    │ • Localized Cycle Validator   │
                    │ • Coordinate Safeguards       │
                    │ • Tenant Boundary Guard       │
                    └───────────────┬───────────────┘
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │    DocumentKnowledgeGraph     │
                    │  (Safe Zero-Pickle JSON Spec) │
                    └───────────────────────────────┘
```

---

## 2. Node and Edge Schema

### Node Schema (`GraphNode`)
Every node represents a canonical entity, visual proposal, or document structural root:
- `node_id`: Stable canonical entity ID (e.g. `ent_pan_001`, `evidence_sig_001`). Display names are **never** used as node IDs.
- `element_type`: `canonical_entity`, `visual_proposal`, `document_root`, or `page_root`.
- `entity_type`: Registered `EntityType` name (e.g. `pan_number`, `person_name`, `total_amount`).
- `canonical_value`: Resolved typed value (string, Decimal, date).
- `display_name`: Human-readable label for diagnostics and UI.
- `sensitivity_tier`: `PII_CRITICAL`, `PII_STANDARD`, `COMMERCIAL_CONFIDENTIAL`, `INTERNAL_OPERATIONAL`, or `PUBLIC`.
- `source_mention_ids`: List of all contributing `EntityMention` IDs.
- `source_document_ids`: List of all contributing parent document IDs.
- `page_provenance`: 1-based page numbers where mentions occurred.
- `evidence_references`: Bounding box, table cell, or comb cell evidence references.
- `coordinate_mapping_status`: Mathematical provenance status (`EXACT_INVERTED`, `IDENTITY_PRISTINE`, `UNTRANSFORMED_FALLBACK`, `NOT_MAPPED`).
- `is_coordinate_verified`: Boolean flag strictly set to `True` only when `EXACT_INVERTED` or `IDENTITY_PRISTINE`.
- `has_conflict`: Boolean flag indicating discrepancies across contributing mentions.
- `conflicting_values`: Preserved list of conflicting values.
- `tenant_id`: Explicit tenant scope identifier.

### Edge Schema (`GraphEdge`)
Every edge represents a directed semantic relationship:
- `edge_id`: Stable unique relationship ID (e.g. `rel_0001`).
- `source_id`: Source `GraphNode` ID.
- `target_id`: Target `GraphNode` ID.
- `relation_type`: Standard semantic relation string conforming to `RelationType`.
- `confidence`: Composite confidence score (0.0..1.0).
- `is_visual_proposal`: Flag indicating visual evidence proposal (strictly decoupled from authentication).
- `has_conflict`: Flag indicating competing relationship targets.
- `evidence_references`: Contributing visual or spatial evidence keys.
- `source_document_ids` & `page_provenance`: Edge-level provenance tracking.

---

## 3. Relationship Direction Conventions

The platform enforces strict semantic directionality:
- `INVOICE` $\xrightarrow{\text{BILLED\_TO}}$ `CUSTOMER` (Person or Organization)
- `INVOICE` $\xrightarrow{\text{SHIPPED\_TO}}$ `ADDRESS`
- `INVOICE` $\xrightarrow{\text{CONTAINS\_LINE\_ITEM}}$ `LINE_ITEM`
- `BANK_ACCOUNT` $\xrightarrow{\text{HELD\_BY}}$ `PERSON` / `ORGANIZATION`
- `IDENTITY_DOCUMENT` $\xrightarrow{\text{DOCUMENT\_OF}}$ `PERSON` (Aadhaar, PAN, Passport, DL $\rightarrow$ Cardholder)
- `PERSON` / `ORGANIZATION` $\xrightarrow{\text{HAS\_IDENTIFIER}}$ `IDENTIFIER` (PAN, Aadhaar, GSTIN)
- `PERSON` / `ORGANIZATION` $\xrightarrow{\text{HAS\_ADDRESS}}$ `ADDRESS`
- Visual Evidence Proposals:
  - `DOCUMENT` / `PERSON` $\xrightarrow{\text{HAS\_SIGNATURE}}$ `evidence_sig_xxx`
  - `DOCUMENT` / `ORGANIZATION` $\xrightarrow{\text{HAS\_STAMP}}$ `evidence_stamp_xxx`
  - `DOCUMENT` / `PERSON` $\xrightarrow{\text{HAS\_PHOTO}}$ `evidence_photo_xxx`

> [!IMPORTANT]
> **Authentication Decoupling**: Visual evidence proposals propose candidate region locations. They strictly **do not** certify identity, signature authenticity, or legal authority.

---

## 4. Cycle-Handling Policy

- **No Global DAG Restriction**: Knowledge graphs naturally contain cycles across ordinary semantic relationships (e.g. mutual associations, shared accounts, or multi-role parties). Imposing a global DAG would artificially reject valid real-world relationships.
- **Localized Hierarchical Cycle Prevention**: Cycle validation is strictly restricted to relationships whose domain semantics prohibit circularity (e.g. `CONTAINS_LINE_ITEM` where an invoice contains an item; an item cannot transitively contain the parent invoice).
- **Preservation on Rejection**: When a prohibited cycle is detected:
  1. The edge is rejected from the graph.
  2. A `GraphValidationFinding(finding_type="rejected_cycle", severity="warning")` is logged.
  3. The rejected relationship is preserved in `DocumentKnowledgeGraph.rejected_edges` without deletion.

---

## 5. Packet and Tenant Isolation Boundaries

- **Packet Scope**: A graph build is strictly scoped to an explicit `packet_id`. It never infers packet or customer identity from file names, paths, or display names.
- **Tenant Scope**: When an explicit `tenant_id` is supplied:
  - All nodes and mentions are validated against the tenant key.
  - Adding an entity or document with a conflicting tenant key immediately raises a `ValueError` (or logs a critical `tenant_mismatch` finding) and blocks ingestion.
  - Cross-customer merging is strictly prohibited.

---

## 6. Coordinate Provenance Safeguards

- **No Blind Trust in `bbox_original`**: Phase 5C helpers fall back to processed coordinates when matrix inversion fails.
- **Audit Verification**:
  - `CoordinateMappingStatus.UNTRANSFORMED_FALLBACK` is strictly flagged as `is_coordinate_verified = False`.
  - Coordinate equality (`bbox_processed == bbox_original`) is **never** accepted as proof of spatial validity.
  - Unverified coordinates emit a `GraphValidationFinding(finding_type="unverified_coordinates")`.

---

## 7. Safe Serialization Format

- **Zero-Pickle Security**: Uses safe JSON serialization. Python `pickle` is prohibited to prevent arbitrary code execution vulnerabilities.
- **Decimal Precision**: Monetary `Decimal` values are encoded deterministically without binary float IEEE 754 precision loss.
- **Enum & Date Preservation**: Enums are serialized to stable string identifiers; dates and timestamps are serialized as ISO 8601 strings.
- **Full Structure Validation**: Reconstructed graphs are fully validated for node and edge integrity before return.

---

## 8. Known Limitations & Future Phase 7 Scope

1. **In-Memory Graph Engine**: Phase 6D executes graph operations in-memory via NetworkX. Persistent storage and distributed graph querying (Neo4j / Amazon Neptune) remain out-of-scope until Phase 7 enterprise deployment.
2. **Deterministic Heuristic Linking**: Relationship extraction relies on layout anchors, reading order, and document classification priors. Deep semantic link-prediction via graph neural networks (GNNs) or fine-tuned LLMs is reserved for Phase 7/RAG extensions.
