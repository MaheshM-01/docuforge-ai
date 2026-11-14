# 📡 DocuForge Enterprise Telecom KYC Appliance
### Autonomous Indian Telecom Customer Acquisition Form (CAF) Extraction & Verification Engine
> **100% On-Premise Execution | Zero Cloud LLMs | 30,000 Documents/Day SLA Throughput**

This repository is a self-contained, turnkey enterprise microservice engineered specifically for Indian Telecom Customer Acquisition Form (CAF) document intelligence.

---

## 🎯 What Does This Engine Do?

This appliance parses scanned Bharti Airtel, Jio, and Vodafone-Idea Customer Acquisition Forms (CAF), extracting:
- **Comb-Box Characters**: 12-digit Aadhaar, 10-digit Allocated Mobile Number, 20-digit SIM ICCID, and 6-digit PIN code.
- **OMR Checkboxes**: Gender (`Male` / `Female`), Subscriber Category (`Individual` / `Corporate`).
- **Biometric Evidence**: High-resolution HSV cropped Customer Photo, Customer Signature, Retailer Rubber Stamp, and Employee Stamp.
- **Multilingual NLP**: Automated script detection supporting English (Latin), Telugu (తెలుగు), Hindi (हिन्दी), Tamil (தமிழ்), Kannada (ಕನ್ನಡ), Malayalam (മലയാളം), Bengali (বাংলা), Gujarati (ગુજરાતી), Gurmukhi (ਪੰਜਾਬੀ), and Odia (ଓଡ଼ିଆ).
- **Multi-Authority Audit Verification**: UIDAI Demographic Auth, DoT TAFCOP 9-SIM check, India Post PIN verification, and Core Telecom BSS/OSS activation.
- **Human-In-The-Loop (HITL)**: Automated manual review routing for confidence scores below threshold (default: 0.85).

---

## 👨‍💻 Quick Start for Fullstack / Frontend Developers

You can run this engine completely standalone using either Docker Compose or local Python.

### Handover Assets in `docs/`:
- 💎 **TypeScript SDK Types**: [`docs/api-types.ts`](docs/api-types.ts)
- 📮 **Postman Collection (17 routes)**: [`docs/docuforge_postman_collection.json`](docs/docuforge_postman_collection.json)
- 📄 **OpenAPI Specification**: [`docs/openapi.json`](docs/openapi.json)
- 📘 **Frontend Integration Contract**: [`docs/FRONTEND_INTEGRATION_GUIDE.md`](docs/FRONTEND_INTEGRATION_GUIDE.md)

---

### Option 1: Docker Compose (1 Command — Recommended)

```bash
docker compose up --build
```

- **Live KYC Testing Dashboard & Ingestion UI**: `http://localhost:8000`
- **Swagger / OpenAPI Interactive Docs**: `http://localhost:8000/docs`
- **PostgreSQL Database**: `localhost:5432` (`docuforge_kyc`)

---

### Option 2: Standalone Local Python

#### 1. Setup Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies (lightweight, zero torch/transformers required)
pip install -r requirements.txt
```

#### 2. Seed Database
```bash
python -m database.seed
```

#### 3. Boot API Server
```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in your browser.

---

## 🔌 Core API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/kyc/extract` | Upload scanned CAF image (`multipart/form-data`) & extract all fields |
| `POST` | `/api/v1/kyc/parse-sample` | Instantly process sample CAF (`APG5152347.jpg`) with live OCR & NLP |
| `GET` | `/api/v1/kyc/records` | List paginated KYC records with filter by status (`AUTO_APPROVED`, `FLAGGED_MANUAL_REVIEW`, `REJECTED`) |
| `GET` | `/api/v1/kyc/records/{id}` | Retrieve complete subscriber demographic details, POA/POI, and cropped evidence URLs |
| `GET` | `/api/v1/kyc/records/{id}/export-json` | Download extracted output JSON file |
| `GET` | `/api/v1/kyc/records/{id}/evidence/{type}` | Stream cropped customer photo, signature, or stamps directly into `<img>` tags |
| `GET` | `/api/v1/kyc/review-queue` | List pending Human-in-The-Loop review items |
| `POST` | `/api/v1/kyc/review-queue/resolve` | Submit agent resolution or correction for a flagged field |
| `POST` | `/api/v1/kyc/records/{id}/override` | Admin decision override (`APPROVED` / `REJECTED`) |
| `POST` | `/api/v1/kyc/verify-external` | Run UIDAI demographic & DoT TAFCOP 9-SIM verification check |
| `POST` | `/api/v1/kyc/activate-sim` | Execute Core Telecom BSS/OSS SIM network activation |
| `GET` | `/api/v1/kyc/analytics/dashboard` | Dashboard metrics: SLA throughput, confidence distribution, script breakdowns |
| `GET` | `/api/v1/health` | System and database liveness probe |

---

## 🧪 Run Automated Tests

```bash
pytest tests/ -v
```

---

## 📁 Folder Structure

```
enterprise_kyc_extractor/
├── api.py                            # FastAPI REST API & routes
├── parser.py                         # AirtelCAFParser (comb-box, OMR, Verhoeff, Luhn)
├── nlp_processor.py                  # Bilingual / Multilingual Indian Script NLP
├── external_integrations.py          # UIDAI, DoT TAFCOP, India Post, BSS/OSS Activation
├── static/                           # Web UI for demo testing
├── docs/                             # TypeScript SDK, Postman, OpenAPI, Frontend Guide
├── database/                         # SQLAlchemy 2.0 Models, Repositories, Seeder
├── models/                           # Pydantic Schemas & Data Contracts
├── output/                           # Extracted JSON & cropped evidence images
├── tests/                            # Automated test suites
├── docker-compose.yml                # Standalone Docker Compose configuration
├── Dockerfile                        # Standalone Dockerfile with multilingual Tesseract
├── requirements.txt                  # Standalone Python dependencies
├── .env.example                      # Environment variables template
└── README.md                         # This file
```
