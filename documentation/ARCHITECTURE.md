# 🌐 Universal AI Document Intelligence Platform
## Architecture Specification Document

### 1. High-Level Modular Monolith Architecture
The Universal AI Document Intelligence Platform is organized as a decoupled, multi-tier modular architecture:

```
[ Client / Webhook / Dashboard ]
             │
             ▼
[ 1. Ingestion Gateway (document_ingestion/) ] ──> Laplacian Blur Quality Check (quality_gate)
             │
             ▼
[ 2. Document & Page Classifier (classification/) ] ──> Unknown Document Fallback Handler
             │
             ▼
[ 3. Adaptive Preprocessor (preprocessing/) ] ──> Deskew, Denoise, CLAHE, Binarization
             │
             ▼
[ 4. Hybrid Extraction Router (router/) ]
     ├── Tier 1: Fast Deterministic (ocr/ + computer_vision/)
     ├── Tier 2: AI Vision & Handwriting (handwriting/ + Qwen2.5-VL)
     └── Tier 3: Specialized CV Seals & Stamps (computer_vision/)
             │
             ▼
[ 5. Entity Normalizer & Sequence Healer (extraction/ + nlp/) ]
             │
             ▼
[ 6. Deterministic & Cross-Doc Validator (validation/) ]
             │
             ▼
[ 7. Risk-Based Decision Engine (decision_engine/) ]
     ├── Auto-Approved (>= 0.85 & Valid) ──> Output Compiler
     └── HITL Review Queue (< 0.85) ──> Human Edit ──> [ Revalidation Gate ]
             │
             ▼
[ 8. Output Compiler & Integrations (export/ + database/) ]
             │
             ▼
[ 9. Conversational Document Intelligence (rag/) ]
```

### 2. Module Directory Responsibilities
- `configs/`: Centralized Pydantic v2 application configuration and rotating loggers.
- `document_ingestion/`: Multi-file upload, PDF page demuxing, format validation, Laplacian blur quality check.
- `classification/`: Document taxonomy identification (Aadhaar, PAN, Passport, Driving License, Invoices, Unknown).
- `preprocessing/`: Adaptive OpenCV pipeline (Hough deskew, Bilateral filter, CLAHE contrast boost, adaptive threshold).
- `ocr/`: PaddleOCR v4 primary printed text extraction and line-level confidence scoring.
- `handwriting/`: Microsoft TrOCR fine-tuned transformer inference for handwritten fields and signatures.
- `computer_vision/`: Dynamic multi-color HSV rubber stamp detection, OMR density analyzer, comb-box segmenter.
- `extraction/`: 2D geometric key-value raycasting, table lattice parser, sequence gap healing.
- `nlp/`: spaCy entity recognition, Indian statutory regexes (GSTIN, PAN, Aadhaar, Dates, Currency).
- `validation/`: Verhoeff algorithm, TRAI SIM ICCID, Mod 11,10 GSTIN, arithmetic reconciler, cross-page entity matcher.
- `decision_engine/`: 4-Factor multi-dimensional risk matrix and HITL review queue coordinator.
- `rag/`: Dense vector indexing, semantic search, and evidence-grounded conversational document QA.
- `database/`: Asynchronous SQLAlchemy models, migrations, and PostgreSQL persistence.
- `api/`: FastAPI v1 REST endpoints with OpenAPI documentation.
- `authentication/`: JWT authentication, password hashing, and role-based access control (RBAC).
- `monitoring/`: Telemetry, CER/WER accuracy metrics, and Indian DPDP compliance audit logger.
- `storage/`: Encrypted file storage for uploads, evidence crops, and generated outputs.

---

### 3. Subsystem Status & Roadmap
- [x] **Phase 0: Enterprise Architecture Blueprint** (Approved)
- [x] **Phase 1: Environment & Modular Scaffold** (Verified: 4/4 passing tests)
- [x] **Phase 2: Document Ingestion & Quality Gate** (Verified: 8/8 passing tests)
- [x] **Phase 3: Document & Page Classification Engine** (Verified: 21/21 passing tests)
- [x] **Phase 4: Advanced Computer Vision Preprocessing** (Verified: 17/17 passing tests, 50/50 total regression)
- [ ] **Phase 5: Intelligent Hybrid Extraction Engine** (Pending Approval)

---

### 4. Phase 3: Document & Page Classification Architecture

The Classification Engine implements a hybrid, 3-tier routing architecture:

```
                      [ Extracted Page Text / Assets ]
                                     │
                                     ▼
                ┌─────────────────────────────────────────┐
                │ Tier 1: Rule-Based & Regex Classifier   │
                │ (Keywords, Exact Pattern Match, Layout) │
                └────────────────────┬────────────────────┘
                                     │
                 ┌───────────────────┴───────────────────┐
                 │ Confidence >= 0.75?                  │
                 ├───────────────────┬───────────────────┤
                YES                 NO
                 │                   │
                 │                   ▼
                 │      ┌─────────────────────────────────┐
                 │      │ Tier 2: Statistical ML Engine   │
                 │      │ (TF-IDF + Calibrated Logistic)  │
                 │      └────────────────┬────────────────┘
                 │                       │
                 │      ┌────────────────┴────────────────┐
                 │      │ Corroboration & Threshold Gate │
                 │      └────────────────┬────────────────┘
                 │                       │
                 ▼                       ▼
            [ Page Classification Result: Class, Conf, Evidence ]
                                     │
                                     ▼
                ┌─────────────────────────────────────────┐
                │ Multi-Document Packet Boundary Splitter │
                │ (Transition Analysis, Envelope Slicing) │
                └────────────────────┬────────────────────┘
                                     │
                                     ▼
                ┌─────────────────────────────────────────┐
                │ Consolidated Classification Result      │
                │ ├── Primary Document Family             │
                │ ├── Segmented Document Packets (1..N)   │
                │ └── Review Escalation Gate (< 0.70)     │
                └─────────────────────────────────────────┘
```

#### Taxonomy Coverage:
1. **Document Families (13 classes)**: Aadhaar Card, PAN Card, Passport, Driving Licence, Bank Statement, Invoice, Receipt, Application Form (CAF/CRF), Agreement / Contract, Educational Certificate, Medical Document, Business Document, Unknown / Unsupported.
2. **Page Categories (10 classes)**: Identity Document, Application Form, Terms & Conditions, Tariff / Pricing, NOC, Bank Details, Signature Page, Supporting Attachment, Invoice Details, Unknown Page.
3. **Multi-Document Packet Separation**: Automatically isolates logical envelopes (e.g. Pages 1-2: Form, Page 3: Aadhaar, Page 4: PAN, Page 5: Terms) while preserving original page references and indices.
4. **Confidence-Gated Human Escalation**: Automatically routes files with confidence `< 0.70` or unclassified pages to the Human-in-the-Loop review queue.

---

### 5. Phase 4: Advanced Computer Vision Preprocessing Architecture

The preprocessing subsystem transforms raw document scans into high-fidelity, OCR-optimized image assets while strictly guaranteeing original image immutability and bidirectional coordinate traceability.

```
                    [ Pristine Input Image (Immutable) ]
                                     │
                                     ▼
                ┌─────────────────────────────────────────┐
                │ 1. Multi-Metric Quality Intelligence    │
                │  - Tenengrad & Laplacian Sharpness      │
                │  - RMS & Local Patch Contrast           │
                │  - MAD High-Frequency Noise Estimate    │
                │  - Text Visibility & Edge Density       │
                │  - Defect Diagnosis Profiling           │
                └────────────────────┬────────────────────┘
                                     │
                                     ▼
                ┌─────────────────────────────────────────┐
                │ 2. Spatial Geometry Rectification       │
                │  - Orientation Detection (0/90/180/270) │
                │  - Hough & Contour Deskewing            │
                │  - 4-Corner Perspective Rectification   │
                │  - Perimeter Scanner Border Cleaning    │
                └────────────────────┬────────────────────┘
                                     │
                                     ▼
                ┌─────────────────────────────────────────┐
                │ 3. Specialized Adaptive Enhancement     │
                │  ├── Balanced Printed: Leveling + CLAHE │
                │  ├── Handwriting: Thin-Stroke Safe      │
                │  ├── Color-Preserved: CIE LAB Luminance │
                │  └── Aggressive Clean: Multi-Stage Bin  │
                └────────────────────┬────────────────────┘
                                     │
                                     ▼
                ┌─────────────────────────────────────────┐
                │ 4. Multi-Candidate Image Optimization   │
                │  [Cand A: Gray] [Cand B: CLAHE]         │
                │  [Cand C: Otsu] [Cand D: Adaptive]      │
                │  [Cand E: Denoised] [Cand F: Sharpened] │
                │  [Cand G: Color Preserved (Optional)]   │
                │  └── Phase 5 OCR Feedback Interface     │
                └────────────────────┬────────────────────┘
                                     │
                                     ▼
                ┌─────────────────────────────────────────┐
                │ 5. Output Standardization & Traceability│
                │  - Standardized Contract:               │
                │      PreprocessedDocumentPage           │
                │  - Bidirectional CoordinateMapper       │
                │      (x_trans, y_trans) <-> (x_orig)    │
                │  - OCR Export: PNG, JPEG, TIFF (300 DPI)│
                └─────────────────────────────────────────┘
```

#### Key Capabilities:
1. **Pristine Immutability**: The original image is never mutated, overwritten, or modified in place. Cryptographic hashes remain constant before and after enhancement.
2. **Coordinate Mapping Inversion**: Downstream OCR bounding boxes from Phase 5 can be mapped backward through rotation, cropping, and scaling transformations to raw document pixel coordinates with sub-pixel precision.
3. **Color & Handwriting Preservation**:
   - Preserves blue ballpoint signatures, purple corporate rubber stamps, and official attestations by processing exclusively in CIE LAB color space.
   - Preserves delicate handwriting loops and prevents character thinning via gentle background leveling and soft Gaussian adaptive binarization.
4. **Phase 5 OCR Feedback Hook**: Exposes `select_best_with_ocr_feedback()` allowing Phase 5's recognition engines (PaddleOCR / TrOCR) to empirically choose the candidate with highest character confidence.


