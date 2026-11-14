# DocuForge AI — Frontend Developer Backend Integration Contract

> **Target Audience:** Frontend UI Engineers building the DocuForge Enterprise KYC Portal (Next.js 14 / React / Vue / Tailwind / Shadcn UI).  
> **Backend Architecture:** FastAPI 0.115 + SQLAlchemy 2.0 + Pydantic v2 + Alembic 1.13 + Local C++ Tesseract OCR + NLP.  
> **Database:** SQLite (local dev) / PostgreSQL (production 30,000 docs/day).

---

## 1. Quickstart — Running the Backend

```bash
# Navigate to project root
cd docuforge-ai

# 1. Run database migrations to head
alembic upgrade head

# 2. Seed database with real Airtel CAF records and sample HITL review items
python -m enterprise_kyc_extractor.database.seed

# 3. Launch FastAPI backend service
uvicorn enterprise_kyc_extractor.api:app --reload --host 0.0.0.0 --port 8000
```

- **Interactive Swagger Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Interactive ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **OpenAPI 3.1 JSON Specification:** `enterprise_kyc_extractor/docs/openapi.json`
- **Ready-to-Use TypeScript SDK Types:** `enterprise_kyc_extractor/docs/api-types.ts`
- **Pre-Configured Postman Collection:** `enterprise_kyc_extractor/docs/docuforge_postman_collection.json`
- **CLI TypeScript Type Generation:**
  ```bash
  npx openapi-typescript enterprise_kyc_extractor/docs/openapi.json -o src/types/api-schema.ts
  ```

---

## 2. API Endpoints Overview

| Method | Endpoint | Description | UI Component / Screen |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service health, DB connection, daily SLA capacity | System Status Badge |
| `POST` | `/api/v1/kyc/extract` | Multipart upload scanned CAF -> OCR/NLP -> DB | Ingestion Dropzone / Upload Modal |
| `POST` | `/api/v1/kyc/parse-sample` | Instantly extracts/loads bundled sample CAF without file prompt | Quick Demo / One-Click Test Bar |
| `GET` | `/api/v1/kyc/records` | Paginated records list with search & decision filter | Records DataGrid / Explorer |
| `GET` | `/api/v1/kyc/records/{id}` | Full record details with evidence crop paths & audit flags | Document Inspector & Detail View |
| `GET` | `/api/v1/kyc/records/{id}/export-json` | Export and download verified output JSON file | Download JSON Button |
| `POST` | `/api/v1/kyc/records/{id}/decision` | Manual override of record decision (`AUTO_APPROVED`/`REJECTED`) | Supervisor Audit Actions |
| `DELETE` | `/api/v1/kyc/records/{id}` | Permanently delete record (cascading) | Record Action Menu |
| `GET` | `/api/v1/kyc/review-queue` | Unresolved flagged review queue items | HITL Manual Review Console |
| `POST` | `/api/v1/kyc/review-queue/{id}/resolve` | Submit operator correction for a single flagged field | Field Correction Modal |
| `POST` | `/api/v1/kyc/verify-external/{id}` | Multi-authority external compliance audit (UIDAI, DoT, India Post) | Compliance & Audit Card |
| `POST` | `/api/v1/kyc/activate-sim/{id}` | Submit verified record to Telecom HLR/HSS Provisioning | Network Activation Button |
| `GET` | `/api/v1/kyc/integrations/health` | Upstream Circuit Breakers & gateway telemetry | Integrations Telemetry Dashboard |
| `GET` | `/api/v1/kyc/batches` | List batch jobs with throughput & ETA | Batch Manager |
| `GET` | `/api/v1/kyc/batches/{batch_id}` | Real-time batch progress & 30k SLA capacity | Batch Progress Bar / Metrics |
| `GET` | `/api/v1/kyc/analytics/dashboard` | Aggregated KPIs (auto-approval %, latency, accuracy matrix) | Executive Dashboard Cards |
| `GET` | `/api/v1/kyc/evidence/{id}/{type}` | Stream biometric crop (`photo`, `signature`, `retailer_stamp`, `employee_stamp`) | Biometric Evidence Preview Cards |

---

## 3. UI Screen Specification & Integration Details

### Screen 1: Executive KPI Dashboard
- **Endpoint:** `GET /api/v1/kyc/analytics/dashboard`
- **Response Structure:**
  ```json
  {
    "total_documents_processed": 2,
    "auto_approved_count": 1,
    "manual_review_records_count": 1,
    "rejected_count": 0,
    "pending_review_fields_count": 2,
    "auto_approval_rate_percent": 50.0,
    "average_latency_ms": 190.5,
    "daily_target_sla": 30000,
    "system_health": "OPTIMAL",
    "accuracy_matrix": {
      "overall_accuracy_percent": 100.0,
      "dataset_fields_evaluated": 11,
      "character_error_rate_cer": 0.0
    }
  }
  ```
- **Widgets to Render:**
  1. **Top Metric Cards:** Total Processed, Auto-Approval Rate (`50.0%`), Average Latency (`190 ms`), Pending Review Fields (`2`).
  2. **30k Daily SLA Gauge:** Shows capacity and daily progress toward 30,000 documents/day.
  3. **Field Accuracy Radar/Bar Chart:** Uses `accuracy_matrix` to show 100% accuracy on Barcode, Name, DOB, Aadhaar, SIM ICCID, and Stamps.

---

### Screen 2: Records Explorer & DataGrid
- **Endpoint:** `GET /api/v1/kyc/records?page=1&page_size=20&search=KANAKA&decision=AUTO_APPROVED`
- **Response Structure:**
  ```json
  {
    "items": [
      {
        "id": "c1f73b22-81e5-4d7a-85b4-9273c5912389",
        "serial_barcode": "APG5152347",
        "full_name": "VADDADI KANAKA PRASAD",
        "allocated_mobile_number": "9676000948",
        "aadhaar_number": "430561792352",
        "decision": "AUTO_APPROVED",
        "overall_confidence": 0.96,
        "flagged_fields_count": 0,
        "processing_time_ms": 190.5,
        "created_at": "2026-11-14T11:30:00"
      }
    ],
    "total": 1,
    "page": 1,
    "page_size": 20,
    "total_pages": 1
  }
  ```
- **UI Features:**
  - Full-text search debounced on `search` param.
  - Decision filter pills (`ALL`, `AUTO_APPROVED`, `MAP_TO_MANUAL_REVIEW`, `REJECTED`).
  - Click row navigates to `/records/{id}`.

---

### Screen 3: Document Inspector & Biometric Verification Studio
- **Endpoint:** `GET /api/v1/kyc/records/{id}`
- **Evidence Images:**
  - Customer Photo: `GET /api/v1/kyc/evidence/{id}/photo`
  - Customer Signature: `GET /api/v1/kyc/evidence/{id}/signature`
  - Retailer Stamp: `GET /api/v1/kyc/evidence/{id}/retailer_stamp`
  - Employee Stamp: `GET /api/v1/kyc/evidence/{id}/employee_stamp`
- **UI Layout (Side-by-Side):**
  - **Left Pane:** Document viewer rendering the high-res scanned CAF with bounding box overlays.
  - **Right Pane:** Tabbed panels:
    - *Tab 1: Extracted Demographics & Identifiers* (comb boxes, Aadhaar, SIM ICCID).
    - *Tab 2: Biometric Crops & Stamps* (Customer photo, signature crop, retailer stamp).
    - *Tab 3: Compliance & Audit Checks* (Verhoeff Aadhaar checksum, SIM ICCID validation, cross-entity match).
    - *Tab 4: NLP Intelligence* (Telugu/English script coverage, Soundex name-to-signature match, NER tokens).

---

### Screen 4: Human-In-The-Loop (HITL) Manual Review Console
- **List Pending Items:** `GET /api/v1/kyc/review-queue?page=1&page_size=20`
- **Resolve / Correct Field:** `POST /api/v1/kyc/review-queue/{item_id}/resolve`
- **Payload:**
  ```json
  {
    "resolved_value": "VADDADI ESWARA RAO",
    "resolved_by": "OPERATOR_RAVEN",
    "status": "RESOLVED",
    "notes": "Verified against physical Aadhaar Card copy"
  }
  ```
- **Response:**
  ```json
  {
    "success": true,
    "item_id": "78a9c1e0-40e1-4b1a-8239-cf12a8435198",
    "field_name": "father_name",
    "resolved_value": "VADDADI ESWARA RAO",
    "parent_record_decision": "AUTO_APPROVED",
    "message": "Field 'father_name' successfully resolved. Document decision is AUTO_APPROVED."
  }
  ```
  *(Note: When the last pending field of a document is resolved, the backend automatically transitions the parent record's decision to `AUTO_APPROVED`!)*

---

### Screen 5: Batch Processing & SLA Capacity Monitor
- **Endpoint:** `GET /api/v1/kyc/batches`
- **Response Structure:**
  ```json
  {
    "items": [
      {
        "batch_id": "BATCH-20261114-002",
        "name": "Daily Ingestion AP Circle - Wave 2",
        "status": "RUNNING",
        "total_files": 15000,
        "processed_count": 8450,
        "auto_approved_count": 8390,
        "manual_review_count": 60,
        "failed_count": 0,
        "throughput_docs_per_sec": 39.1,
        "progress_percent": 56.3,
        "estimated_remaining_seconds": 167.5,
        "started_at": "2026-11-14T11:00:00"
      }
    ],
    "total": 1
  }
  ```

---

## 4. TypeScript Client Code Example

```typescript
// Example React Hook / Service Client
export const fetchKYCDashboard = async () => {
  const res = await fetch("http://localhost:8000/api/v1/kyc/analytics/dashboard");
  if (!res.ok) throw new Error("Failed to load KYC analytics");
  return res.json();
};

export const resolveReviewItem = async (itemId: string, resolvedValue: string, operator: string) => {
  const res = await fetch(`http://localhost:8000/api/v1/kyc/review-queue/${itemId}/resolve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      resolved_value: resolvedValue,
      resolved_by: operator,
      status: "RESOLVED",
      notes: "Audited in manual review console"
    })
  });
  return res.json();
};
```
