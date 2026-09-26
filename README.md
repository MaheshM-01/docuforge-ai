# DocuForge AI 🔥

### AI-Powered Document Intelligence Platform — No-LLM Architecture — India-First

> **From unstructured documents to verified, business-ready data and automated workflows.**
> Every feature of a world-class IDP platform — built entirely without LLM APIs.

---

## 🎯 What is DocuForge AI?

DocuForge AI is an **India-first, configurable Document-to-Business-Action Intelligence Platform**. Unlike generic OCR tools, it converts any unstructured document into verified, business-ready data and routes it directly into the customer's workflow — **Tally, Zoho, ERP, WhatsApp, or Excel**.

### Core Value Proposition

- 📄 **Any Document** → OCR → Understand → Validate → Business-specific Output → Action
- 🇮🇳 **Indian documents** (GST, PAN, Aadhaar, Tally formats) handled natively
- 📱 WhatsApp photo of invoice → auto-extracted → **Tally XML in 30 seconds**
- 🔒 Offline-capable Docker deploy — works without internet on factory floors
- 🔍 Evidence-grounded: every field traceable to page number + bounding box
- 💰 **Zero LLM token cost** — 85–92% gross margin from day 1

---

## 🏗️ Architecture

```
Document (PDF / Image / WhatsApp / Email)
    ↓
Preprocessing (Denoise → Deskew → Contrast → Page Segment)
    ↓
OCR + Layout (PaddleOCR v3 — Text + BBox + Confidence)
    ↓
Classification (DistilBERT → Invoice / PO / Resume / Form…)
    ↓
Extraction (SpaCy NER + Regex Rules + LayoutLM Tables)
    ↓
Validation (Rule Engine + Cross-doc Check + Anomaly ML)
    ↓
Human Review (Confidence < 0.80 → flagged for verification)
    ↓
Output Compiler (Excel / Tally XML / JSON / CSV / PDF / API)
    ↓
Action (Tally Import → ERP Push → WhatsApp Reply)
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Backend** | Python 3.11 + FastAPI + Uvicorn |
| **OCR** | PaddleOCR v3 (multilingual, layout-aware) |
| **Classification** | DistilBERT fine-tuned on RVL-CDIP |
| **NER** | SpaCy custom model + Regex rules |
| **Tables** | PaddleOCR TableStructureRecognizer + LayoutLM |
| **Search** | FAISS + sentence-transformers + BM25 |
| **Database** | PostgreSQL + pgvector |
| **Task Queue** | Redis + Celery |
| **Automation** | n8n (WhatsApp / Email workflows) |
| **Frontend** | React |
| **Deployment** | Docker + Docker Compose |

---

## 📊 Evaluation Benchmarks

| Metric | Target | Tool |
|--------|--------|------|
| OCR Accuracy (CER) | < 4% | jiwer |
| Field Extraction (F1) | > 89% | seqeval |
| Doc Classification | > 94% | sklearn |
| Table Extraction | > 87% | Custom evaluator |
| Processing Speed | < 15 sec/doc | time module |
| Auto-approval Rate | > 88% | Dashboard |
| Cost per Document | < ₹0.15 | Cloud billing |

---

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/docuforge-ai.git
cd docuforge-ai

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Start with Docker Compose
docker-compose up -d

# Run the API server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs will be available at `http://localhost:8000/docs`

---

## 📁 Project Structure

```
docuforge-ai/
├── app/
│   ├── api/              # FastAPI route handlers
│   ├── core/             # Business logic (OCR, NER, validation)
│   ├── models/           # SQLAlchemy database models
│   ├── schemas/          # Pydantic request/response schemas
│   ├── templates/        # Jinja2 output templates (Tally XML, Excel)
│   ├── rules/            # YAML business rules
│   ├── config.py
│   └── main.py
├── models/               # Trained ML models
├── data/                 # Training & evaluation data
├── tests/                # Unit & integration tests
├── evaluation/           # Benchmark scripts & results
├── frontend/             # React plugin UI
├── workflows/            # n8n workflow definitions
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

---

## 🏆 Why No-LLM?

| Factor | LLM-based Competitor | DocuForge AI |
|--------|---------------------|-------------|
| API Cost (10K pages/day) | ₹3-9 lakh/month | ₹0 |
| Inference Speed | 1-5 seconds | < 100ms |
| Offline Capability | ❌ | ✅ Docker deploy |
| Data Privacy | Data leaves premises | ✅ On-prem option |
| Gross Margin | 40-60% | 85-92% |

LLM is available as an **optional premium add-on** (feature-flagged, default OFF) for advanced Q&A and summarization.

---

## 📈 Roadmap

- **V1** (Weeks 1-8): Finance vertical — Invoice + PO processing, Tally XML, WhatsApp
- **V2** (Months 3-5): Semantic search, cross-doc validation, email ingestion
- **V2.5** (Months 5-6): Vertical packs — HR, Logistics, Education, Lending
- **V3** (Months 6-9): Indic languages, handwriting, on-prem, DPDP compliance
- **V4** (Month 9+): Optional LLM, Schema Marketplace, international expansion

---

## 🤝 Contributing

Contributions are welcome! Please read our contributing guidelines before submitting PRs.

---

## 📜 License

Proprietary — © 2026 neuralz.ai. All rights reserved.

---

**Built with ❤️ in Madurai, India**
*Prepared by Mahesh (Maheshwaran M) — neuralz.ai*
