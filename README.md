# DocuForge AI — Enterprise Document Intelligence Platform

DocuForge AI is a local, offline-capable document intelligence platform combining deterministic OCR, Vision-Language Models (VLM), visual grounding, spatial key-value extraction, statutory validation, and conservative human-in-the-loop (HITL) review routing.

---

## Architecture Overview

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

---

## Prerequisites & Model Setup

- **Python:** 3.10–3.13 (tested on Windows 11 with Python 3.13.13, PyTorch 2.11.0+cu128, CUDA 12.8)
- **GPU (Recommended):** NVIDIA GPU with 8 GB+ VRAM for `Qwen2-VL-2B-Instruct` (NF4) + `EGM-4B` (NF4)

> **Note on Model Weights:** Multi-gigabyte model weights are excluded from Git. Download/cache them locally before running GPU VLM/grounding features:
> - `Qwen/Qwen2-VL-2B-Instruct` (via Hugging Face cache)
> - `NVIDIA EGM-4B` placed under `models/EGM-4B/` (optional; required only for native EGM visual grounding)
> - `RapidOCR` ONNX models (bundled/downloaded by `rapidocr-onnxruntime`)

---

## Installation & Configuration

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```powershell
   copy .env.example .env
   ```
   Edit `.env` and set a strong `DOCUFORGE_API_KEY` (or `DOCUFORGE_API_KEYS` JSON mapping). Authentication is **fail-closed** when `DOCUFORGE_AUTH_ENABLED=true` and no keys are configured.

---

## Running the Server

Start the FastAPI platform on dual-stack port `8080`:

```powershell
.\.venv\Scripts\python.exe run_server.py
```

### Key API Endpoints
- `GET /api/v1/health` — System health and subsystem readiness
- `POST /api/v1/documents/extract` — Universal document extraction (PDF/image upload)
- `POST /api/v1/extract-caf` — Telecom CAF structured extraction
- `POST /api/v1/extract-qwen2vl` — Localized Qwen2-VL extraction
- `POST /api/v1/extract-egm` — EGM-4B visual grounding
- Interactive Swagger UI: `http://localhost:8080/docs` (when `ENABLE_DOCS=true`)

---

## Running Tests

Run the full automated test suite (sanitized synthetic fixtures):

```powershell
.\.venv\Scripts\python.exe -m pytest --tb=short -q
```

Run security and authentication tests only:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_adversarial_security.py tests/test_api_integration.py tests/test_step8_security_hardening.py -v
```
