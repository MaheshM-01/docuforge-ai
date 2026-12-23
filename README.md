# DocuForge AI — Enterprise Document Intelligence Platform

DocuForge AI is a local, offline-capable document intelligence platform combining deterministic OCR, Vision-Language Models (VLM), visual grounding, spatial key-value extraction, statutory validation, and conservative human-in-the-loop (HITL) review routing.

---

## Features & Architecture

```
Document Upload (PDF / Image)
    ↓
Native 1:1 Rasterizer & Ingestion Quality Gate (PyMuPDF + OpenCV)
    ↓
Primary Full-Page OCR: RapidOCR (ONNX Runtime DBNet + CRNN/SVTR)
    ↓
Spatial Key-Value & Domain Parsers (kept + low-confidence lines preserved)
    ↓
Localized ROI & Handwriting Fallback: Qwen/Qwen2-VL-2B-Instruct (NF4 CUDA)
    ↓
Visual Grounding (Signatures, Stamps, Photos): NVIDIA EGM-4B (NF4 CUDA)
    ↓
Candidate Arbitration, Statutory Validation (Verhoeff / Luhn) & Review Routing
```

- **No Silent Data Loss:** Preserves both kept (`>= 0.5`) and low-confidence (`< 0.5`) OCR lines alongside full candidate and confidence provenance.
- **Conservative Review Routing:** Uncertain or mismatched extractions are flagged (`NEEDS_REVIEW` / `MAP_TO_MANUAL_REVIEW`) rather than silently promoted to `VERIFIED`.
- **Fail-Closed API Security:** Environment-only API key authentication (`DOCUFORGE_AUTH_ENABLED=true` rejects requests when no keys are configured).

---

## System Requirements

- **OS:** Windows 11 / Linux
- **Python:** 3.10–3.13 (verified on Windows 11 with Python 3.13.13, PyTorch 2.11.0+cu128, CUDA 12.8)
- **GPU (Recommended):** NVIDIA GPU with 8 GB+ VRAM for co-resident `Qwen2-VL-2B-Instruct` (NF4) + `EGM-4B` (NF4) (`~4.2–4.4 GB` peak allocated VRAM)
- **CPU Fallback:** RapidOCR runs on `CPUExecutionProvider` if ONNX Runtime CUDA 13 dependencies (`cublasLt64_13.dll` / cuDNN 9) are absent

---

## Installation & Model Provisioning

### 1. Python Environment & Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Model Provisioning (Excluded from Git)
Multi-gigabyte model weights are excluded from Git and must be provisioned locally before running GPU VLM/grounding endpoints:
- **`Qwen/Qwen2-VL-2B-Instruct`:** Download/cache into your local Hugging Face cache (`huggingface-cli download Qwen/Qwen2-VL-2B-Instruct`).
- **`NVIDIA EGM-4B`:** Place weights under `models/EGM-4B/` (optional; required only for native EGM visual grounding).
- **`RapidOCR`:** ONNX detection/recognition models are provisioned via `rapidocr-onnxruntime`.

### 3. Environment Configuration
```powershell
copy .env.example .env
```
Edit `.env` and configure `DOCUFORGE_API_KEY` (or `DOCUFORGE_API_KEYS` JSON mapping). Keep `ENABLE_DOCS=true` only in trusted local environments.

---

## Running the Server & API Endpoints

Start the FastAPI platform on port `8080`:
```powershell
.\.venv\Scripts\python.exe run_server.py
```

- **Swagger UI:** `http://127.0.0.1:8080/docs`
- **API Endpoints:**
  - `GET /api/v1/health` — System health, supported document types, and default threshold
  - `POST /api/v1/documents/extract` — Universal document extraction (PDF/image upload)
  - `POST /api/v1/extract-caf` — Telecom CAF structured extraction
  - `POST /api/v1/process-caf-pipeline` — Full CAF extraction + validation pipeline
  - `POST /api/v1/extract-qwen2vl` — Localized Qwen2-VL-2B extraction
  - `POST /api/v1/extract-egm` — NVIDIA EGM-4B visual grounding (signatures, stamps, photos)

### Sample Synthetic API Request
```powershell
curl.exe -X POST "http://127.0.0.1:8080/api/v1/documents/extract" -F "file=@synthetic_sample.pdf"
```

---

## Running Tests

Run the complete sanitized test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest --tb=short -q
```

Run security and fail-closed authentication tests:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_adversarial_security.py tests/test_api_integration.py tests/test_step8_security_hardening.py -v
```

---

## Known Limitations

- **Cursive Handwriting Ceiling:** Handwritten cursive South-Indian names remain accuracy-limited (`0/4` exact in Phase 16 benchmark across 5 model families; `2/4` exact on Dev-4).
- **Blind Holdout Evaluation Status:** Historical Blind-12 accuracy was `50.67%` (`38/75` Page 1 fields) in Phase 13.3; later Phase 14–17 changes have **not** been re-evaluated on Blind-12.
- **Domain Coverage:** Non-CAF generalization has **not** been validated (`0` real non-CAF PDFs evaluated in benchmark suites).
- **Dataset & Fine-Tuning Status:** Phase 20D baseline benchmarking and QLoRA fine-tuning have **not** been performed.
- **Human-in-the-Loop Requirement:** Human review remains necessary for uncertain, handwritten, or conflicting fields (`NEEDS_REVIEW` / `MAP_TO_MANUAL_REVIEW`).
