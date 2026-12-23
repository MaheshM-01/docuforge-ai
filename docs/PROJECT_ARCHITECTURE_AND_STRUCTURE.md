# DOCUFORGE AI — COMPREHENSIVE PROJECT ARCHITECTURE & STRUCTURE SPECIFICATION

**Document Version:** 1.0.0  
**Project Root:** `<PROJECT_ROOT>`  
**Active Production API:** `app/main.py:app` (FastAPI)  
**Target Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU (8GB VRAM) / Intel x86_64 CPU  
**Runtime:** Python 3.13.13 (`.venv`) on Windows  

---

## 1. System Overview & Architecture Diagram

DocuForge AI is an enterprise-grade document extraction, OCR, handwriting recognition, and visual grounding engine designed specifically for Indian identity (Aadhaar, PAN, Passport, Voter ID) and telecommunications Customer Application Forms (e.g., Airtel CAF).

The application is structured into four primary layers:
1. **API & Security Gateway:** FastAPI with API key verification, MIME/magic byte validation, rate limiting, and CORS security.
2. **Document Ingestion & Preprocessing:** PDF rendering (PyMuPDF / pdf2image), deskewing, quality gating, DPI normalization (target ~300 DPI).
3. **Multi-Model Inference & Extraction Engines:** 
   - RapidOCR (DBNet detection + CRNN text recognition)
   - Microsoft TrOCR (`trocr-base-handwritten`) for cursive script
   - NVIDIA EGM-4B Visual Grounding Engine (`Qwen2.5-VL-4B-Instruct` via 4-bit NF4 BitsAndBytes quantization)
   - Visual Asset Verifier (OpenCV morphological analysis for photos, stamps, and signatures)
4. **Spatial Key-Value Association & Normalization:** Geometric bounding box analysis, semantic datatype validators, and cross-page reconciliation.

### High-Level Architecture Flow (Mermaid)

```mermaid
flowchart TD
    Client["Client / Upstream Consumer"] -->|"Multipart POST /api/v1/documents/extract"| API["FastAPI Gateway (app/main.py)"]
    
    subgraph Security ["Security & Gateway Layer"]
        API --> Sec["Security Hardening (app/core/security.py)"]
        Sec --> Val["MIME & Magic Bytes Validation"]
    end
    
    subgraph Ingestion ["Ingestion & Preprocessing"]
        Val --> Extractor["UniversalDocumentExtractor (extraction/universal_extractor.py)"]
        Extractor --> PDF["PDF Render / Normalize (fitz / pdf2image)"]
        PDF --> Orient["Orientation / Preprocessing (deskew)"]
    end
    
    subgraph MultiTierClassify ["Tiered Document Classification"]
        Orient --> ClfFast["Tier 1: Fast-Path Rule Classifier (document_classifier.py)"]
        ClfFast -.->|If Ambiguous| ClfML["Tier 2: ML Classifier (TF-IDF + SGDClassifier)"]
    end
    
    subgraph OCRInference ["OCR & Visual Perception"]
        Orient --> OCR["RapidOCR Engine (rapidocr_pdf_cropper.py)"]
        Orient --> EGM["NVIDIA EGM-4B Grounding Engine (egm_grounding_engine.py)"]
        OCR -->|Low Confidence / Cursive| TrOCR["Microsoft TrOCR (trocr_inference.py)"]
    end
    
    subgraph VisualAssetVerification ["Visual Asset Verification (Zero-OCR)"]
        EGM -->|Applicant Photo Crop| PhotoVer["Photo Verifier (photo_verifier.py)"]
        EGM -->|Signature / Stamp Box| StampSig["Stamp & Signature Analyzer (OpenCV)"]
    end
    
    subgraph SpatialAnalysis ["Spatial Key-Value & Table Extraction"]
        OCR --> Spatial["Spatial KV Extractor (spatial_kv_extractor.py)"]
        OCR --> Table["Table Extractor (tabula / camelot / heuristic)"]
        Spatial --> SemanticVal["Semantic Type Validator (Mobile, PAN, Aadhaar, Bank)"]
    end
    
    subgraph Reconciliation ["Cross-Page Reconciliation & Review Gate"]
        SemanticVal --> Recon["Cross-Page Reconciler (cross_page_reconciler.py)"]
        PhotoVer --> Recon
        StampSig --> Recon
        Recon --> ReviewGate{"Human Review Check"}
    end
    
    ReviewGate -->|"status: approved / flagged"| JSONOut["Structured Extraction Response (JSON)"]
    JSONOut --> Client
```

---

## 2. End-to-End Pipeline Execution Order

When a document is submitted to the active production endpoint (`POST /api/v1/documents/extract`), the system executes strictly in the following 13 steps:

1. **Authentication & Rate Limiting:**
   - Evaluated by `app/core/security.py` dependencies.
   - Enforces `DOCUFORGE_API_KEY` header verification (when enabled) and sliding window rate limits.
2. **File Signature & Magic-Byte Validation:**
   - Raw bytes inspected to prevent extension spoofing (ensuring PDF `25 50 44 46` or valid JPEG/PNG magic headers).
3. **Session Initialization & Request Parsing:**
   - Handled by `api/v1/documents.py` router. Dispatches to `UniversalDocumentExtractor.extract_document(file_bytes)`.
4. **Multi-Page Normalization:**
   - PyMuPDF (`fitz`) or `pdf2image` converts input pages to 300 DPI RGB NumPy arrays (`H x W x 3`).
5. **Tier 1 & Tier 2 Classification:**
   - Text extracted from page 1 is scanned by `DocumentClassifier`:
     - Fast-path checks passport regex (requiring alphanumeric code + corroborating keywords), Aadhaar (masked/12-digit format), Airtel CAF tokens, Voter ID, and PAN.
     - Ambiguous texts fall back to the TF-IDF vectorizer + SGDClassifier trained model.
6. **High-Resolution OCR:**
   - `RapidOCRPDFCropper` executes DBNet text detection and CRNN character recognition across all pages.
   - Yields bounding boxes `[x1, y1, x2, y2]`, text tokens, and per-token confidence scores.
7. **Handwriting Recognition Fallback:**
   - Bounding boxes flagged with low recognition confidence or cursive features are routed to `microsoft/trocr-base-handwritten`.
8. **NVIDIA EGM-4B Visual Grounding:**
   - High-resolution page images are fed to `models/EGM-4B` (`Qwen2.5-VL-4B-Instruct` 4-bit NF4 quantized on GPU).
   - Generates visually grounded coordinates for `APPLICANT_PHOTOGRAPH`, `SIGNATURE`, `OFFICIAL_STAMP`, and identity barcodes.
9. **Visual Asset Verification (No False OCR):**
   - Applicant photos are processed strictly by `photo_verifier.py` (aspect ratio, face-color distribution, non-zero entropy). No false OCR strings are fabricated.
   - Signatures are evaluated for stroke density and blue/black ink ratio.
   - Stamps undergo area validation ($\le 25\%$ page area) and aspect ratio checks ($0.5 \le \text{ratio} \le 2.0$) to reject whole-form bounding boxes.
10. **Spatial Key-Value Association:**
    - `spatial_kv_extractor.py` scans text tokens using directional spatial search (Right-Horizontal and Downward-Vertical).
    - Links detected field labels (e.g., `Mobile No:`, `Aadhaar No:`, `Bank A/C:`) to candidates within dynamic geometric thresholds.
11. **Semantic Datatype Validation:**
    - KV pairs pass through regex and checksum validation:
      - `Mobile`: Must be valid 10-digit Indian MSISDN; rejects service names.
      - `Bank Account`: Must be numeric digits; rejects physical branch addresses.
      - `Aadhaar`: Verifies 12 digits or Verhoeff checksum.
12. **Cross-Page Reconciliation:**
    - `cross_page_reconciler.py` aggregates multi-page document data:
      - Checks consistency of Name, Father's Name, DOB, and ID numbers across pages.
      - Detects missing mandatory attachments (e.g., identity proof photo, live applicant photo).
13. **Final Response JSON Assembly:**
    - Produces canonical response adhering to the DocuForge AI specification, setting `review_required` and `review_reasons` if reconciliation flags discrepancies.

---

## 3. Directory & File Structure Map

```text
<PROJECT_ROOT>\
│
├── app/                                # PRODUCTION FASTAPI APPLICATION
│   ├── api/                            # API route definitions
│   │   ├── auth.py                     # API key & token auth handlers
│   │   ├── health.py                   # /health and /live probes
│   │   └── v1/                         # API v1 endpoints
│   │       ├── api.py                  # API router aggregation
│   │       ├── documents.py            # Active /api/v1/documents/* routes
│   │       └── endpoints.py            # Auxiliary v1 endpoint definitions
│   ├── core/                           # Application core services
│   │   ├── cache.py                    # In-memory Redis/local caching
│   │   ├── config.py                   # Pydantic BaseSettings (Production config)
│   │   ├── errors.py                   # Exception handlers and HTTP error schemas
│   │   ├── logging.py                  # Structured JSON logging configuration
│   │   ├── middleware.py               # Request tracing, correlation IDs, security headers
│   │   ├── monitoring.py               # Prometheus metrics & performance tracing
│   │   ├── pipeline.py                 # Core DocuForgePipeline class
│   │   └── security.py                 # Security validation, MIME checks, API auth
│   ├── models/                         # Domain Pydantic schemas (Document, Extraction, Page)
│   ├── schemas/                        # Request and response contract schemas
│   ├── services/                       # Extraction and document storage services
│   └── main.py                         # PRODUCTION ENTRY POINT (FastAPI app instance)
│
├── extraction/                         # ACTIVE PERCEPTION & EXTRACTION SUBSYSTEM
│   ├── universal_extractor.py          # Primary extraction coordinator (UniversalDocumentExtractor)
│   ├── egm_grounding_engine.py         # NVIDIA EGM-4B (Qwen2.5-VL-4B) inference & grounding
│   ├── rapidocr_pdf_cropper.py         # RapidOCR (DBNet + CRNN) page extraction
│   ├── trocr_inference.py              # Microsoft TrOCR handwriting recognition
│   ├── spatial_kv_extractor.py         # Directional spatial key-value association
│   ├── document_classifier.py          # Fast-path regex + ML document type classifier
│   ├── cross_page_reconciler.py        # Multi-page identity & consistency validation
│   ├── photo_verifier.py               # Visual asset verification for applicant photos
│   ├── field_mapper.py                 # Form-specific canonical field mapping
│   ├── enhanced_field_extractor.py     # Regex/heuristic token field extractor
│   ├── table_extractor.py              # Grid and line table parser
│   ├── vlm_engine.py                   # Vision-Language Model interface
│   ├── visual_cropper.py               # Visual bbox cropping & coordinate transformer
│   └── omr_detector.py                 # Optical mark recognition for checkboxes/bubbles
│
├── document_ingestion/                 # INGESTION & QUALITY PREPROCESSING
│   ├── ingestion_service.py            # File loading & stream buffering
│   ├── pdf_processor.py                # PyMuPDF rendering & page rasterization
│   └── quality_gate.py                 # Blur detection, DPI check, contrast scoring
│
├── nlp/                                # NATURAL LANGUAGE PROCESSING SUBSYSTEM
│   ├── graph_engine.py                 # Knowledge graph construction for entities
│   ├── graph_models.py                 # NetworkX / semantic graph data structures
│   ├── key_value_extractor.py          # Secondary heuristic key-value engine
│   ├── ner_engine.py                   # Named Entity Recognition (spacy / regex)
│   ├── normalization.py                # Date, currency, and string normalizers
│   ├── packet_intelligence.py          # Multi-document KYC packet assembler
│   └── rule_matcher.py                 # Keyword & rule dictionary matcher
│
├── models/                             # AI MODEL WEIGHTS & ARTIFACTS
│   ├── EGM-4B/                         # NVIDIA EGM-4B (9.2 GB safetensors + config)
│   └── trocr-base-handwritten/         # Local TrOCR cached weights (when downloaded)
│
├── backend/                            # PHASE 11 LEGACY BACKEND ORCHESTRATOR
│   ├── orchestrator.py                 # MasterPipelineOrchestrator class
│   ├── config.py                       # Backend internal settings
│   ├── pipeline_manager.py             # Task queue & pipeline manager
│   ├── database/                       # SQLite / SQLAlchemy persistent session models
│   ├── security/                       # Legacy auth mechanisms
│   └── storage/                        # Document artifact & upload storage service
│
├── api/                                # PHASE 11 LEGACY REST API (Secondary Router)
│   ├── app.py                          # Secondary FastAPI application entry point
│   ├── router.py                       # Route definitions for legacy /api/v1/process
│   ├── auth.py                         # Legacy Bearer auth
│   └── schemas.py                      # Legacy request/response schemas
│
├── enterprise_kyc_extractor/           # STANDALONE ENTERPRISE KYC MODULE
│   ├── api.py                          # Standalone KYC API router
│   ├── core.py                         # Specialized KYC verification logic
│   └── pipeline.py                     # Standalone KYC processing pipeline
│
├── configs/                            # GLOBAL CONFIGURATION SETTINGS
│   └── settings.py                     # Legacy / standalone pipeline settings
│
├── tests/                              # TEST SUITE (Unit, Integration, Security, EGM-4B)
│   ├── test_step8_security_hardening.py# Security & startup validation tests
│   ├── test_phase2_egm_grounding.py    # EGM-4B visual grounding tests
│   ├── test_egm_remediation.py         # EGM-4B remediation verification tests
│   └── test_*.py                       # 90+ additional regression test files
│
├── docs/                               # SYSTEM DOCUMENTATION & SPECIFICATIONS
│   ├── PRODUCTION_HARDENING_MASTER_SPEC.md
│   ├── STEP8_DEPLOYMENT_SECURITY_GUIDE.md
│   └── PROJECT_ARCHITECTURE_AND_STRUCTURE.md
│
├── airtel client/                      # CLIENT-FACING MIRROR REPOSITORY
│   └── (100% synchronized mirror of app, extraction, core, and docs)
│
├── run_server.py                       # Uvicorn server launcher
├── requirements.txt                    # Project dependency specification
└── .env.example                        # Documented environment template
```

---

## 4. Comprehensive 47-Component Inventory Table

The following table catalogs the 47 critical modules across DocuForge AI, their exact implementation paths, connection status, upstream inputs, and downstream outputs:

| # | File Path | Class / Primary Function | Architectural Role | Status in Production | Upstream Input | Downstream Output |
|---|---|---|---|---|---|---|
| 1 | `app/main.py` | `app`, `lifespan` | Production Gateway Entry Point | **Active (Primary)** | HTTP Client Requests | Dispatches to API routers |
| 2 | `app/core/security.py` | `SecurityValidator`, `validate_file_upload` | Upload & Header Security | **Active** | `UploadFile`, HTTP Headers | Safe byte streams / 401/400 exceptions |
| 3 | `app/core/config.py` | `Settings` | Environment & System Configuration | **Active** | `.env`, System Environment | Pydantic Settings instance |
| 4 | `app/core/pipeline.py` | `DocuForgePipeline` | Standard Core Pipeline Coordinator | **Active** | Ingestion streams | Core extraction dictionaries |
| 5 | `app/api/v1/documents.py` | `extract_document_endpoint` | Primary Document Extraction Endpoint | **Active** | `POST /api/v1/documents/extract` | Formatted JSON response |
| 6 | `app/api/health.py` | `health_check`, `live_check` | Health & Kubernetes Readiness Probes | **Active** | `GET /health` | System health status JSON |
| 7 | `extraction/universal_extractor.py` | `UniversalDocumentExtractor` | Primary Multi-Page Extraction Coordinator | **Active** | Document raw bytes | Unified multi-page extraction dict |
| 8 | `extraction/egm_grounding_engine.py` | `EGMBoundingBoxEngine` | NVIDIA EGM-4B Visual Grounder | **Active** | High-res page images (`np.ndarray`) | Bounding boxes for stamps, photos, signatures |
| 9 | `extraction/photo_verifier.py` | `PhotoVerifier` | Visual Photo Verifier (Zero-OCR) | **Active** | Applicant photo crops | Confidence, dimensions, face metrics |
| 10 | `extraction/rapidocr_pdf_cropper.py` | `RapidOCRPDFCropper` | RapidOCR (DBNet+CRNN) Driver | **Active** | Rasterized page image | Words, bounding boxes, OCR confidence |
| 11 | `extraction/trocr_inference.py` | `TrOCRInferenceEngine` | Handwritten Text Transformer | **Active** | Low-confidence text crops | Decoded handwriting strings |
| 12 | `extraction/spatial_kv_extractor.py` | `SpatialKVExtractor` | Geometric Spatial KV Associator | **Active** | OCR tokens + Page geometry | Structured Key-Value pairs |
| 13 | `extraction/document_classifier.py` | `DocumentClassifier` | 2-Tier Rule + ML Classifier | **Active** | OCR text & tokens | Document type + confidence score |
| 14 | `extraction/cross_page_reconciler.py` | `CrossPageReconciler` | Multi-Page Entity Reconciler | **Active** | Per-page extracted entities | Reconciled entity fields + review flags |
| 15 | `extraction/field_mapper.py` | `FieldMapper` | Canonical Field Key Normalizer | **Active** | Raw spatial KV pairs | Normalized schema keys |
| 16 | `extraction/enhanced_field_extractor.py` | `EnhancedFieldExtractor` | Secondary Regex Field Extractor | **Active** | Full document text | Regex-matched identity attributes |
| 17 | `extraction/visual_cropper.py` | `VisualCropper` | Coordinate BBox Cropper | **Active** | Page image + Bounding boxes | Image crops + metadata |
| 18 | `app/core/middleware.py` | `RequestCorrelationMiddleware` | Security & Correlation Header Middleware | **Active** | Incoming HTTP requests | Enriched request state |
| 19 | `app/core/logging.py` | `setup_logging` | Structured JSON Logger | **Active** | Python log records | Formatted JSON stdout/file logs |
| 20 | `app/core/monitoring.py` | `MetricsTracker` | Performance Metrics Collector | **Active** | Endpoint executions | Prometheus / internal counters |
| 21 | `app/core/cache.py` | `CacheService` | Result & Token Cache Manager | **Active** | Cache keys, hashes | Cached extraction responses |
| 22 | `app/core/errors.py` | Global Exception Handlers | Error Standardization | **Active** | Unhandled Python exceptions | RFC-7807 compliant error payloads |
| 23 | `document_ingestion/ingestion_service.py` | `IngestionService` | Stream Ingestion & Magic Check | Secondary (Legacy Phase 11) | Uploaded streams | Validated temp files |
| 24 | `document_ingestion/pdf_processor.py` | `PDFProcessor` | PyMuPDF Multi-Page Renderer | Secondary (Legacy Phase 11) | PDF bytes | Rendered PIL images & DPI stats |
| 25 | `document_ingestion/quality_gate.py` | `QualityGate` | Image Blur & DPI Quality Gate | Secondary (Legacy Phase 11) | Rendered images | Quality pass/fail score |
| 26 | `backend/orchestrator.py` | `MasterPipelineOrchestrator` | Phase 11 Multi-Stage Pipeline Orchestrator | Secondary (Legacy Phase 11) | Document tasks | Stage-by-stage execution results |
| 27 | `backend/pipeline_manager.py` | `PipelineManager` | Async Background Task Worker | Secondary (Legacy Phase 11) | Queued task IDs | Asynchronous completion state |
| 28 | `backend/database/models.py` | `DocumentRecord`, `JobRecord` | SQLAlchemy Persistent ORM Models | Secondary (Legacy Phase 11) | Session DB transactions | SQLite / PostgreSQL tables |
| 29 | `backend/storage/document_store.py` | `DocumentStore` | File System Artifact Store | Secondary (Legacy Phase 11) | Processed images & JSON | Local storage file paths |
| 30 | `api/app.py` | `app` | Legacy Phase 11 API Gateway | Secondary (Legacy Phase 11) | Legacy HTTP calls | Legacy pipeline routes |
| 31 | `api/router.py` | Legacy API Router | Routes for `/api/v1/process` | Secondary (Legacy Phase 11) | Client requests | Triggers `MasterPipelineOrchestrator` |
| 32 | `nlp/graph_engine.py` | `GraphEngine` | Entity Relationship Knowledge Graph | Secondary (Legacy Phase 11) | Extracted entities | NetworkX relationship graphs |
| 33 | `nlp/graph_models.py` | Graph Data Schemas | Graph Node & Edge Models | Secondary (Legacy Phase 11) | Graph engine | Pydantic graph models |
| 34 | `nlp/key_value_extractor.py` | `KeyValueExtractor` | NLP Dependency KV Extractor | Secondary (Legacy Phase 11) | Raw text tokens | Extracted KV tuples |
| 35 | `nlp/ner_engine.py` | `NEREngine` | Named Entity Recognition Engine | Secondary (Legacy Phase 11) | Document text | PERSON, ORG, LOC entity tags |
| 36 | `nlp/normalization.py` | `TextNormalizer` | Date, Phone, Name Normalization | Secondary (Legacy Phase 11) | Unstructured string values | ISO-formatted normalized values |
| 37 | `nlp/packet_intelligence.py` | `PacketIntelligence` | Multi-Document Dossier Assembler | Secondary (Legacy Phase 11) | Set of document extractions | Unified customer profile dossier |
| 38 | `nlp/rule_matcher.py` | `RuleMatcher` | Heuristic Rule Matcher | Secondary (Legacy Phase 11) | Cleaned tokens | Matched entity tags |
| 39 | `extraction/table_extractor.py` | `TableExtractor` | Grid / Borderless Table Extractor | Secondary (Legacy Phase 11) | Page image / PDF stream | Extracted table matrices |
| 40 | `extraction/omr_detector.py` | `OMRDetector` | Checkbox & Radio Bubble Detector | Secondary (Legacy Phase 11) | Form page image | Marked vs Unmarked status dict |
| 41 | `extraction/vlm_engine.py` | `VLMEngine` | Generic VLM Inference Client | Secondary (Legacy Phase 11) | Visual prompts + Image | Generic textual responses |
| 42 | `enterprise_kyc_extractor/api.py` | Enterprise KYC Router | Standalone KYC Endpoints | Tertiary (Standalone Module) | Custom KYC payloads | KYC verification JSON |
| 43 | `enterprise_kyc_extractor/core.py` | `EnterpriseKYCExtractor` | Enterprise KYC Processor | Tertiary (Standalone Module) | Input documents | Verification status report |
| 44 | `enterprise_kyc_extractor/pipeline.py` | `KYCPipeline` | Enterprise Processing Workflow | Tertiary (Standalone Module) | Document streams | Enterprise structured records |
| 45 | `configs/settings.py` | `Settings` | Legacy Duplicate Configuration | Standalone / Disconnected | Environment | Alternate config dictionary |
| 46 | `app/api/auth.py` | API Key Auth Dependency | Fast API Auth Dependency Provider | **Active** | Security header | Validated API client |
| 47 | `app/services/document_service.py` | `DocumentService` | Document Persistence & Query Service | **Active** | Core pipeline results | Stored documents & audit trails |

---

## 5. Agent & Engine Communication & Data Flow

Inter-module communication in the active pipeline is purely in-memory, passing strongly typed Pydantic models or clean dictionaries. No inter-process message queues (e.g. Celery / RabbitMQ) are invoked during synchronous document extraction.

### Core Data Models Across Boundaries

```text
[HTTP Upload Request]
       │
       ▼ (Raw Bytes)
[SecurityValidator] ──► (Validated Bytes + MIME)
       │
       ▼
[UniversalDocumentExtractor]
       │
       ├─► [PyMuPDF Rasterizer] ─────────► List[PageImage (np.ndarray HxWx3)]
       │
       ├─► [DocumentClassifier] ─────────► ClassificationResult (doc_type: str, confidence: float)
       │
       ├─► [RapidOCRPDFCropper] ────────► List[OCRPageResult]:
       │                                     - words: List[str]
       │                                     - boxes: List[[x1, y1, x2, y2]]
       │                                     - confidences: List[float]
       │
       ├─► [TrOCRInferenceEngine] ───────► (Patches low-confidence handwriting tokens)
       │
       ├─► [EGMBoundingBoxEngine] ───────► List[EGMGroundingBox]:
       │                                     - class_name: "APPLICANT_PHOTOGRAPH" | "SIGNATURE" | "OFFICIAL_STAMP"
       │                                     - box_2d: [ymin, xmin, ymax, xmax] (normalized 0-1000)
       │                                     - pixel_box: [x1, y1, x2, y2]
       │                                     - localization_confidence: float
       │
       ├─► [PhotoVerifier] ──────────────► PhotoMetrics (valid: bool, confidence: float, face_detected: bool)
       │
       ├─► [SpatialKVExtractor] ─────────► List[KeyValuePair]:
       │                                     - key: str
       │                                     - value: str
       │                                     - confidence: float
       │                                     - bbox: [x1, y1, x2, y2]
       │                                     - validation_status: "valid" | "flagged"
       │
       └─► [CrossPageReconciler] ────────► ReconciliationResult:
                                             - reconciled_fields: Dict[str, Any]
                                             - missing_fields: List[str]
                                             - review_required: bool
                                             - review_reasons: List[str]
```

---

## 6. API Endpoint to Internal Engine Mapping Matrix

| HTTP Method | Route | Responsible Handler | Primary Engines Invoked | Purpose |
|---|---|---|---|---|
| `POST` | `/api/v1/documents/extract` | `app/api/v1/documents.py` | `UniversalDocumentExtractor`, `RapidOCR`, `EGM-4B`, `TrOCR`, `SpatialKV` | **Primary Production Extraction API** (Full Indian KYC + Airtel CAF extraction) |
| `POST` | `/api/v1/documents/classify` | `app/api/v1/documents.py` | `DocumentClassifier` (Tier 1 Rule + Tier 2 ML) | Standalone document classification |
| `POST` | `/v1/ocr` | `app/api/v1/endpoints.py` | `DocuForgePipeline`, `RapidOCR` | Pure text extraction without KV parsing |
| `POST` | `/v1/extract` | `app/api/v1/endpoints.py` | `DocuForgePipeline`, `SpatialKVExtractor` | Standard extraction via core pipeline |
| `POST` | `/v1/validate` | `app/api/v1/endpoints.py` | `DocuForgePipeline`, Validation Rules | Field schema & checksum validation |
| `POST` | `/v1/export` | `app/api/v1/endpoints.py` | `DocuForgePipeline` | Export extraction to PDF/CSV/Excel |
| `GET` | `/health` | `app/api/health.py` | System Diagnostics | Liveness & readiness check (Public) |
| `GET` | `/live` | `app/api/health.py` | System Diagnostics | Minimal liveness probe |
| `GET` | `/docs` | FastAPI Swagger UI | OpenAPI Generator | API documentation (conditional on `ENABLE_DOCS`) |
| `POST` | `/api/v1/process` | `api/router.py` (Legacy) | `MasterPipelineOrchestrator` | Legacy Phase 11 multi-stage processing |
| `POST` | `/api/v1/kyc/extract` | `enterprise_kyc_extractor/api.py` | `EnterpriseKYCExtractor` | Standalone KYC module processing |

---

## 7. AI Models, Quantization, Hardware Target & Fallbacks

| Model Name | Task / Role | Weights Location | Execution Device | Precision / Quantization | Fallback Hierarchy |
|---|---|---|---|---|---|
| **RapidOCR** (DBNet + CRNN) | Printed text detection & OCR | ONNX embedded models | CPU / CUDA (Auto) | Float32 ONNX Runtime | Falls back to CPU execution if CUDA unavailable |
| **Microsoft TrOCR** (`trocr-base-handwritten`) | Cursive handwriting transcription | HuggingFace / local cache | GPU (`cuda:0`) / CPU | FP16 on GPU, Float32 on CPU | Fallback to CRNN printed OCR token if TrOCR fails |
| **NVIDIA EGM-4B** (`Qwen2.5-VL-4B-Instruct`) | Visual grounding (Photo, Stamp, Signature) | `models/EGM-4B/` (9.2 GB) | NVIDIA RTX 5050 (8GB VRAM) | **4-bit NF4** (`BitsAndBytesConfig`, compute dtype FP16) | Dynamic rule-based morphological fallback if VRAM $\ge 90\%$ or GPU missing |
| **Document Classifier** (Tier 1) | Fast-path Regex Pattern Matching | In-memory rules (`document_classifier.py`) | CPU | Deterministic Regex & Keyword matching | Falls back to Tier 2 ML Classifier |
| **Document Classifier** (Tier 2) | Statistical text classification | `models/classifier.joblib` (or vectorizer) | CPU | TF-IDF + SGDClassifier | Falls back to `document_type: generic_document` (confidence: 0.5) |
| **Photo Verifier** | Applicant photo verification | OpenCV Python | CPU | Deterministic Computer Vision | Returns `{present: False, confidence: 0.0}` on error |
| **Stamp & Signature Analyzer** | Ink & stroke validation | OpenCV Python | CPU | Adaptive thresholding & color segmentation | Returns uncalibrated presence flag |

---

## 8. Output JSON Schema & Field Lifecycle

When a document extraction completes, the JSON payload follows this normalized schema:

```json
{
  "document_id": "doc_318d8fbf6032",
  "document_type": "airtel_caf",
  "classification_confidence": 0.95,
  "classification_reason": "Matched operator tokens: airtel, caf, customer application form",
  "ocr_status": "success",
  "pages_processed": 3,
  "pages": [
    {
      "page_number": 1,
      "dimensions": {"width": 2479, "height": 3508},
      "text_density": 0.42,
      "key_value_pairs": {
        "mobile_number": {
          "value": "9876543210",
          "confidence": 0.94,
          "bbox": [512, 1024, 750, 1060],
          "validation_status": "valid"
        },
        "customer_name": {
          "value": "RAJESH KUMAR",
          "confidence": 0.92,
          "bbox": [512, 1100, 920, 1135],
          "validation_status": "valid"
        }
      },
      "visual_elements": {
        "applicant_photograph": {
          "detected": true,
          "localization_confidence": 0.85,
          "bbox": [1800, 250, 2300, 850],
          "photo_verification": {
            "is_valid_face": true,
            "face_confidence": 0.91,
            "color_entropy": 4.8
          }
        },
        "signatures": [
          {
            "bbox": [1700, 2900, 2200, 3100],
            "ink_type": "blue_ink",
            "localization_confidence": 0.85
          }
        ],
        "stamps": []
      }
    }
  ],
  "extracted_entities": {
    "name": "RAJESH KUMAR",
    "mobile_number": "9876543210",
    "identity_type": "aadhaar",
    "identity_number": "XXXX-XXXX-1234",
    "address": "FLAT 402, GALAXY APARTMENTS, NEW DELHI 110001"
  },
  "tables": [],
  "missing_fields": [],
  "illegible_fields_count": 0,
  "reconciliation": {
    "status": "APPROVED",
    "review_required": false,
    "review_reasons": []
  }
}
```

### Key Field Generation Logic:
- `document_type`: Derived from `DocumentClassifier`. Requires multi-token corroboration (e.g. passport requires alphanumeric book code + passport keyword).
- `missing_fields`: Calculated by inspecting mandatory fields for the classified document type. If any mandatory field is missing or marked illegible, it is added to `missing_fields`.
- `review_required`: Set to `true` if `missing_fields` is non-empty, cross-page values conflict, or a signature is missing from a mandatory signature page.
- **Rule of Integrity:** `reconciliation.status = "APPROVED"` and `review_required = true` can **never** coexist. If `review_required` is `true`, status is forced to `MANUAL_REVIEW_REQUIRED`.

---

## 9. Critical Architectural Risk Gaps & Technical Debt

During our exhaustive code audit of all 358 Python files in the repository, 8 key architectural risk gaps were identified:

1. **Pipeline Divergence (3 Active Co-existing Pipelines):**
   - Pipeline 1: `UniversalDocumentExtractor` (used by `/api/v1/documents/*`)
   - Pipeline 2: `DocuForgePipeline` (used by `/v1/extract`)
   - Pipeline 3: `MasterPipelineOrchestrator` (used by legacy `/api/v1/process`)
   - *Risk:* Fixes applied to `UniversalDocumentExtractor` (e.g., EGM-4B or Passport rules) do not automatically benefit `/v1/extract` or legacy Phase 11.
2. **Configuration Divergence:**
   - `app/core/config.py` uses modern Pydantic `BaseSettings` (`DOCUFORGE_` prefix).
   - `configs/settings.py` uses plain dictionaries / class attributes without environment variable overrides.
3. **Dual Table Extraction Engines:**
   - `extraction/table_extractor.py` and `app/services/table_service.py` both implement independent table parsers with distinct bounding box schemas.
4. **Dual Spatial KV Extraction Engines:**
   - `extraction/spatial_kv_extractor.py` (Active production, highly calibrated) vs `nlp/key_value_extractor.py` (Rule/heuristic, legacy).
5. **Disconnected Phase 8–11 Subsystems:**
   - Modules in `nlp/` (`graph_engine.py`, `packet_intelligence.py`) are only imported by `backend/orchestrator.py` and are not invoked during standard `/api/v1/documents/extract` execution.
6. **Double Repository Mirroring Overhead:**
   - The root codebase and `airtel client/` directory contain near-identical copies of code. Changes must always be mirrored to prevent regression during testing.
7. **Hardcoded Fallback Sensitivities:**
   - RapidOCR confidence threshold (< 0.6) for TrOCR triggering is sensitive to document scan quality and should be externally configurable via `app/core/config.py`.
8. **Asynchronous Processing Inconsistency:**
   - While FastAPI endpoints run asynchronously (`async def`), underlying OCR and EGM-4B inference routines run synchronously on the CPU/GPU thread, potentially blocking the event loop under concurrent load without threadpool offloading (`starlette.concurrency.run_in_threadpool`).

---

## 10. 4-Tier Subsystem Classification Matrix

| Tier | Subsystem Classification | Components Included | Current Status | Recommendation |
|---|---|---|---|---|
| **Tier 1** | **Active Production Core** | `app/main.py`, `app/api/v1/documents.py`, `extraction/universal_extractor.py`, `egm_grounding_engine.py`, `spatial_kv_extractor.py`, `rapidocr_pdf_cropper.py`, `trocr_inference.py`, `photo_verifier.py`, `cross_page_reconciler.py`, `app/core/security.py` | **100% Active & Operational** (All tests passing) | Maintain strict regression testing and mirror synchronization. |
| **Tier 2** | **Secondary Operational Endpoints** | `app/api/v1/endpoints.py` (`/v1/ocr`, `/v1/extract`, `/v1/validate`, `/v1/export`), `app/core/pipeline.py` | Operational | Align data schemas with `UniversalDocumentExtractor`. |
| **Tier 3** | **Legacy Backend Pipeline** | `backend/orchestrator.py`, `backend/pipeline_manager.py`, `api/app.py`, `api/router.py`, `document_ingestion/*` | Legacy (Phase 11) | Maintain for backwards compatibility or deprecate in v2. |
| **Tier 4** | **Unreferenced / Standalone Modules** | `nlp/graph_engine.py`, `nlp/packet_intelligence.py`, `enterprise_kyc_extractor/*`, `configs/settings.py` | Isolated / Unreferenced by Production Gateway | Consolidate into modular plugins or archive. |

---

*Authored by DocuForge AI Architecture Team — November 2026*
