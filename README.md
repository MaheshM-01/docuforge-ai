# DocuForge AI 🔥

### Autonomous Multimodal Document Intelligence Platform & Enterprise Telecom KYC Engine
> **100% On-Premise Execution | Zero-Cloud LLM Architecture | 30,000 Documents/Day SLA Throughput**

---

## 🎯 Platform Overview

DocuForge AI is a high-throughput, on-premise Document-to-Business-Action Intelligence Platform engineered for enterprise compliance, financial workflows, and telecom subscriber onboarding (KYC).

### Subsystems Included:
1. **Enterprise Telecom KYC Ingestion Engine (`enterprise_kyc_extractor/`)**:
   - **Autonomous Airtel/Telecom CAF (Customer Acquisition Form) Extraction**: Comb-box character segmentation, OMR checkbox state recognition, Verhoeff D5 Aadhaar checksum validation, and SIM ICCID ITU-T E.118 Luhn check.
   - **Bilingual & Multilingual Indian Script Support**: English (Latin), Telugu (తెలుగు), Hindi (हिन्दी), Tamil (தமிழ்), Kannada (ಕನ್ನಡ), Malayalam (മലയാളം), Bengali (বাংলা), Gujarati (ગુજરાતી), Gurmukhi (ਪੰਜਾਬੀ), Odia (ଓଡ଼ିଆ).
   - **Multi-Authority Audit Verification**: UIDAI Demographic Auth, DoT TAFCOP 9-SIM fraud limits, India Post PIN code directory, and Core Telecom BSS/OSS activation.
   - **Relational Persistence & Human-in-the-Loop (HITL)**: Full SQLAlchemy 2.0 + PostgreSQL / SQLite storage, automated low-confidence review queues, and automatic JSON exports (`output/json/{barcode}_extracted.json`).
2. **Universal Multimodal Document Engine (`app/`)**:
   - Layout-aware OCR (XY-Cut reading order sorting), 2D spatial key-value raycasting, invoice/PO parsing, and Universal Markdown/Tally XML exporters.

---

## 👨‍💻 Frontend & Fullstack Developer Quick Start

If you are a frontend / fullstack developer building or connecting a client UI (React, Vite, Next.js, Vue, mobile apps) to DocuForge AI, everything is pre-configured and turnkey.

### Developer Handover Assets:
- 📘 **Frontend Integration Guide**: [`enterprise_kyc_extractor/docs/FRONTEND_INTEGRATION_GUIDE.md`](file:///c:/-----Raven-----/ai%20doc%20intelligence/docuforge-ai/enterprise_kyc_extractor/docs/FRONTEND_INTEGRATION_GUIDE.md)
- 💎 **TypeScript SDK Types**: [`enterprise_kyc_extractor/docs/api-types.ts`](file:///c:/-----Raven-----/ai%20doc intelligence/docuforge-ai/enterprise_kyc_extractor/docs/api-types.ts)
- 📮 **Postman Collection (17 routes)**: [`enterprise_kyc_extractor/docs/docuforge_postman_collection.json`](file:///c:/-----Raven-----/ai%20doc%20intelligence/docuforge-ai/enterprise_kyc_extractor/docs/docuforge_postman_collection.json)
- 📄 **OpenAPI Specification**: [`enterprise_kyc_extractor/docs/openapi.json`](file:///c:/-----Raven-----/ai%20doc%20intelligence/docuforge-ai/enterprise_kyc_extractor/docs/openapi.json)

---

### Option 1: One-Command Docker Compose (Recommended)

Requires Docker Desktop. Spins up the production API server and PostgreSQL database with optimized pooling:

```bash
docker compose up --build
```

- **KYC Demo UI & API Dashboard**: `http://localhost:8000`
- **Interactive OpenAPI Docs**: `http://localhost:8000/docs`
- **PostgreSQL Database**: `localhost:5432` (`docuforge_kyc`)

---

### Option 2: Local Python Startup (Standalone Mode)

#### 1. Setup Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### 2. Run Database Migrations & Initial Seed Data
```bash
# Run schema migrations (creates all PostgreSQL / SQLite tables)
alembic upgrade head

# Seed initial baseline CAF records and HITL review queue
python -m enterprise_kyc_extractor.database.seed
```

#### 3. Start the API Server
```bash
# Boot the Telecom KYC REST API Server with hot reload
uvicorn enterprise_kyc_extractor.api:app --reload --host 0.0.0.0 --port 8000
```

Open your browser at `http://localhost:8000` to interact with the system.

---

## 🔌 Core API Endpoints for Frontend Integration

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/kyc/extract` | Upload scanned CAF image (`multipart/form-data`) & extract all fields |
| `POST` | `/api/v1/kyc/parse-sample` | Instantly process sample CAF (`APG5152347.jpg`) with live OCR & NLP |
| `GET` | `/api/v1/kyc/records` | List paginated KYC records with filter by status (`AUTO_APPROVED`, `FLAGGED_MANUAL_REVIEW`, `REJECTED`) |
| `GET` | `/api/v1/kyc/records/{id}` | Retrieve complete subscriber demographic details, POA/POI, and cropped evidence URLs |
| `GET` | `/api/v1/kyc/records/{id}/export-json` | Download extracted output JSON file |
| `GET` | `/api/v1/kyc/records/{id}/evidence/{evidence_type}` | Stream cropped customer photo, signature, or stamps directly into `<img>` tags |
| `GET` | `/api/v1/kyc/review-queue` | List pending Human-in-The-Loop review items |
| `POST` | `/api/v1/kyc/review-queue/resolve` | Submit agent resolution or correction for a flagged field |
| `POST` | `/api/v1/kyc/records/{id}/override` | Admin decision override (`APPROVED` / `REJECTED`) |
| `POST` | `/api/v1/kyc/verify-external` | Run UIDAI demographic & DoT TAFCOP 9-SIM verification check |
| `POST` | `/api/v1/kyc/activate-sim` | Execute Core Telecom BSS/OSS SIM network activation |
| `GET` | `/api/v1/kyc/analytics/dashboard` | Dashboard metrics: SLA throughput, confidence distribution, script breakdowns |
| `GET` | `/api/v1/health` | System and database liveness probe |

---

## 🧪 Automated Test Suite

To verify all backend services and algorithms:

```bash
# Run all unit, integration, and database contract tests
pytest enterprise_kyc_extractor/tests/ -v

# Run fast external regulatory integration tests
pytest enterprise_kyc_extractor/tests/test_external_integrations.py -v
```

---

## 📁 Repository Structure

```
docuforge-ai/
├── enterprise_kyc_extractor/         # Core Telecom KYC Extraction & Persistence Subsystem
│   ├── api.py                        # FastAPI REST API & routes
│   ├── parser.py                     # AirtelCAFParser (comb-box, OMR, Verhoeff, Luhn)
│   ├── nlp_processor.py              # Bilingual / Multilingual Indian Script NLP
│   ├── external_integrations.py      # UIDAI, DoT TAFCOP, India Post, BSS/OSS Activation
│   ├── static/                       # Built-in Web Explorer & Live KYC Ingestion UI
│   ├── docs/                         # Frontend Developer Package (TS SDK, Postman, OpenAPI)
│   ├── database/                     # SQLAlchemy 2.0 Models, Repositories, Connection Pool & Seeder
│   ├── models/                       # Pydantic Schemas & Data Contracts
│   ├── output/                       # Evidence images & persisted JSON outputs
│   └── tests/                        # 50+ Automated Pytest suites
├── app/                              # Universal Multimodal Document Subsystem (Invoices, POs)
├── alembic/                          # Database schema migration revisions
├── docker-compose.yml                # Production multi-container composition
├── Dockerfile                        # Multi-stage production container with Tesseract & OpenCV
├── requirements.txt                  # Python production dependencies
└── README.md                         # This file
```

---

## 📜 License & Compliance

Proprietary — © 2026 neuralz.ai. All rights reserved.
Engineered for strict on-premise execution complying with Indian DPDP Act 2023, DoT Telecom KYC guidelines, and UIDAI demographic verification standards.
