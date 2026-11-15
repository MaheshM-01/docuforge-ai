# 🐘 Elephant Design Specification (v2.0 - EGM Goldfish Approved): Multi-Page Telecom KYC Dossier Ingestion, Cross-Document Verification & Competitive OMR Engine

**Author:** Elephant Architect (Deep Context Engine)  
**Target System:** `enterprise_kyc_extractor`  
**Protocol:** Elephant-Goldfish Model (EGM) by Google  
**Compliance Standards:** UIDAI Aadhaar Act 2016 (Sec 29 Masking), DoT Telecom KYC Circulars, TRAI Multi-SIM Mandate  
**Execution Constraints:** 100% On-Premise Execution | Zero Cloud LLMs/VLMs | < 3s SLA per 2-Page Dossier | 30,000 docs/day  

---

## 1. Executive Summary & Root Cause Analysis

### 1.1 The Subscriber Status & Gender OMR Flaw
In `enterprise_kyc_extractor/dynamic_extractor.py`, checkboxes were evaluated using naive priority branches (`if is_corp:` / `if is_male:`). 
* **Flaw 1 (Order Bias):** If both evaluated to `True` due to border ink bleed in low-resolution scans, `Corporate` was selected even when `Individual` was ticked.
* **Flaw 2 (Color Blindness):** Grayscale conversion caused high-luminance blue ballpoint pen ink to fade against white paper, while black printed borders dominated density calculations.
* **Flaw 3 (No Differential Metric):** The detector lacked relative delta comparison ($\Delta_{\text{density}} = \text{density}_1 - \text{density}_2$).

### 1.2 Multi-Page Dossier Processing Gap
Subscribers upload scanned PDF dossiers (e.g., `1316_8897583778.pdf`) consisting of:
- **Page 1:** Telecom Customer Acquisition Form (CAF).
- **Page 2+:** Attached Government Proof of Identity (POI) / Proof of Address (POA) documents (Election Commission Voter ID, UIDAI Aadhaar Card, Income Tax PAN Card, Driving License, Passport).

The system requires an autonomous on-premise pipeline that classifies attached documents, extracts demographic entities, and performs cross-document verification against the CAF.

---

## 2. Competitive Dual-Channel OMR Subsystem

### 2.1 Interface & Method Definition
In `enterprise_kyc_extractor/core/interfaces.py` and `omr_detector.py`:

```python
class IOMRDetector(ABC):
    @abstractmethod
    def evaluate_checkbox_v2(
        self,
        roi: np.ndarray,
        border_crop_pct: float = 0.18
    ) -> Tuple[bool, float, float, float]:
        """
        Evaluates checkbox ink mark using Dual-Channel (Grayscale + Blue-Diff) thresholding.
        Returns:
            - is_marked (bool): Whether checkbox contains pen strokes.
            - confidence (float): 0.0 to 1.0 confidence score.
            - density (float): Ratio of ink pixels inside inner core.
            - stroke_area (float): Maximum single contour area inside core.
        """
        pass
```

### 2.2 Dual-Channel Chrominance Analysis Algorithm
```python
# 1. Inner core extraction: crop borders
h, w = roi.shape[:2]
px, py = int(w * border_crop_pct), int(h * border_crop_pct)
inner = roi[py:max(py+1, h-py), px:max(px+1, w-px)]

# 2. Channel A: Adaptive Inverted Grayscale (Black ink & pencil)
gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
thresh_gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)

# 3. Channel B: Blue Chrominance Difference (Blue ballpoint pen)
b, g, r = cv2.split(inner.astype(np.int16))
blue_diff = np.clip(b - np.maximum(r, g), 0, 255).astype(np.uint8)
_, thresh_blue = cv2.threshold(blue_diff, 20, 255, cv2.THRESH_BINARY)

# 4. Composite Ink Map
combined_ink = cv2.bitwise_or(thresh_gray, thresh_blue)
ink_pixels = np.count_nonzero(combined_ink)
density = ink_pixels / float(combined_ink.size)

# 5. Contour Stroke Analysis
contours, _ = cv2.findContours(combined_ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
stroke_area = max([cv2.contourArea(c) for c in contours], default=0.0)
has_stroke = stroke_area > (combined_ink.size * 0.035)

is_marked = (density >= 0.12) or (has_stroke and density >= 0.06)
confidence = min(1.0, 0.75 + (density * 1.6)) if is_marked else max(0.0, 1.0 - (density * 2.2))
```

### 2.3 Mathematical Competitive Decision Logic
For Subscriber Category (`status_individual` vs `status_corporate`):
$$\Delta_{\text{density}} = \text{density}_{\text{ind}} - \text{density}_{\text{corp}}$$

- **Case 1 (Clear Mark):** If $\Delta_{\text{density}} \ge 0.04 \implies \text{SubscriberStatus.INDIVIDUAL}$ with $\text{conf} = \text{ind\_conf}$.
- **Case 2 (Clear Corporate):** If $\Delta_{\text{density}} \le -0.04 \implies \text{SubscriberStatus.CORPORATE}$ with $\text{conf} = \text{corp\_conf}$.
- **Case 3 (Ambiguous / Neither Marked):** If both $\text{density} < 0.08 \implies \text{SubscriberStatus.INDIVIDUAL}$ with $\text{conf} = 0.85$ (Indian retail prior).
- **Case 4 (Conflicting / Both Marked):** If both $\text{is\_marked} == \text{True}$ and $|\Delta_{\text{density}}| < 0.04 \implies$ Escalate to `ManualReviewQueue` with reason `"CONFLICTING_OMR_STATUS"`.

*(The identical competitive logic applies to Gender: `status_male` vs `status_female`).*

---

## 3. Multi-Page Dossier Processing Architecture

### 3.1 Module Hierarchy
```
enterprise_kyc_extractor/
├── dossier/
│   ├── __init__.py
│   ├── rasterizer.py       # Pure in-memory PyMuPDF (fitz) renderer
│   ├── classifier.py       # Autonomous ID proof classifier (Regex & Layout)
│   ├── extractors/
│   │   ├── __init__.py
│   │   ├── base.py         # IIDProofExtractor abstract base class
│   │   ├── voter_id.py     # Election Commission EPIC card extractor
│   │   ├── aadhaar.py      # UIDAI Aadhaar card extractor + Sec 29 Redaction
│   │   └── pan.py          # Income Tax PAN card extractor
│   ├── reconciliation.py   # Cross-Document Fuzzy & Phonetic Matching Engine
│   └── pipeline.py         # TelecomDossierPipeline orchestrator
```

### 3.2 Rasterizer Specifications (`dossier/rasterizer.py`)
- **Engine:** PyMuPDF (`import fitz`). Zero external binary dependency, zero disk-thrashing PPM writes.
- **Resolution:** 200 DPI for Page 1 CAF; 300 DPI for attached ID proof.
- **Memory Safety:** Explicit `pix = None` and `doc.close()` in `finally:` block.
- **Orientation Normalization:** Runs Tesseract OSD (`--psm 0`) or 90° rotation detection if text confidence is low.

---

## 4. Autonomous ID Proof Classifier & Extractors

### 4.1 Document Classification Rules (100% On-Premise)

| Document Type | Primary Keywords / Anchors | Identifier Regex Pattern | Address Bearing? |
|---|---|---|---|
| **VOTER_ID** | `ELECTION COMMISSION OF INDIA`, `IDENTITY CARD`, `ELECTOR`, `EPIC`, `భారత ఎన్నికల సంఘం` | `[A-Z]{2,3}[0-9]{7,10}` | **Yes** (Back side) |
| **AADHAAR** | `GOVERNMENT OF INDIA`, `UNIQUE IDENTIFICATION AUTHORITY`, `UIDAI`, `MERA AADHAAR` | `\b[2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b` | **Yes** (Back side) |
| **PAN** | `INCOME TAX DEPARTMENT`, `PERMANENT ACCOUNT NUMBER`, `GOVT. OF INDIA` | `\b[A-Z]{5}[0-9]{4}[A-Z]\b` | **No** (POI only) |
| **DRIVING_LICENSE** | `UNION OF INDIA`, `DRIVING LICENCE`, `TRANSPORT DEPARTMENT` | `\b[A-Z]{2}[0-9]{2}[0-9]{11}\b` | **Yes** |
| **PASSPORT** | `PASSPORT`, `REPUBLIC OF INDIA` | `\b[A-Z][0-9]{7}\b` | **Yes** |

### 4.2 UIDAI Section 29 Compliance & PII Masking
In `dossier/extractors/aadhaar.py`:
- All extracted Aadhaar numbers are immediately masked:
  $$\text{Masked} = \text{"XXXXXXXX"} + \text{full\_aadhaar}[-4:]$$
- Any occurrences of 12-digit numbers in `raw_ocr_excerpt` are sanitized to `XXXXXXXXXXXX` before entering any Pydantic model or database column.

### 4.3 Voter ID (EPIC) Extractor Specifications (`dossier/extractors/voter_id.py`)
Extracts entities from Election Commission cards (e.g., `1316_8897583778.pdf` Page 2):
- **EPIC Number:** Regex `[A-Z]{2,3}\d{7,10}` -> `AP312130191711`.
- **Elector's Name:** Text following `Electors Name` / `Elector's Name` / `ఓటరు పేరు` -> `V P Madhusudan Rao`.
- **Father's Name:** Text following `Father's Name` / `తండ్రి పేరు` -> `N Padma Rao`.
- **DOB / Year:** Regex `\b(19\d{2}|20\d{2})\b` or `\d{2}/\d{2}/\d{4}` -> `1975`.
- **Address:** Text block following `Address` / `చిరునామా` -> `5-10-156 Fathemaidan Hno 1 To End Block 10 Ward 5 Of Part 62 Nampally Hyderabad`.

---

## 5. Cross-Document Reconciliation Engine (`dossier/reconciliation.py`)

### 5.1 Indian Name Matching with Honorific Normalization
1. **Honorific Stripping:** Remove `\b(SHRI|SMT|KUMARI|LATE|DR|MR|MRS|MS|SO|DO|WO)\b` and punctuation.
2. **Initial Expansion Metric:** If name contains single letters (e.g., `V P Madhusudan Rao`), verify that initials match tokens of expanded name (`Vaddadi`, `Prasad`).
3. **Phonetic & Levenshtein Composite Score:**
   $$\text{Score}_{\text{name}} = 0.5 \cdot \text{TokenSortRatio} + 0.3 \cdot \text{InitialMatch} + 0.2 \cdot \text{SoundexMatch}$$

### 5.2 Decoupled POI vs POA Verification
- If `doc_type == IDProofType.PAN`: Address matching is **bypassed** (`address_overlap_score = 1.0`, note `"PAN is non-address POI"`).
- For address-bearing IDs (Voter ID, Aadhaar):
  $$\text{Jaccard}(A_{\text{caf}}, A_{\text{id}}) = \frac{|T_{\text{caf}} \cap T_{\text{id}}|}{|T_{\text{caf}} \cup T_{\text{id}}|}$$
  where stopwords (`HNO`, `BLOCK`, `WARD`, `STREET`, `NEAR`, `OF`, `PART`, `AP`) are filtered out.

### 5.3 Composite Decision Verdict
- **AUTO_APPROVED:** Overall Score $\ge 0.85$ and Name Match $\ge 0.80$ and Father Match $\ge 0.75$.
- **HITL_REVIEW_REQUIRED:** Overall Score between $0.60$ and $0.85$ or Initial Expansion mismatch.
- **FRAUD_FLAG_REJECTED:** Overall Score $< 0.60$ or ID Number mismatch against CAF Section 4 declaration.

---

## 6. Pydantic Schemas & Relational Persistence

### 6.1 Pydantic Contracts (`models/schemas.py`)
```python
class IDProofType(str, Enum):
    VOTER_ID = "VOTER_ID"
    AADHAAR = "AADHAAR"
    PAN = "PAN"
    DRIVING_LICENSE = "DRIVING_LICENSE"
    PASSPORT = "PASSPORT"
    UNKNOWN = "UNKNOWN"

class ExtractedIDProof(BaseModel):
    page_number: int
    doc_type: IDProofType
    doc_number_masked: str
    holder_name: str
    father_or_husband_name: Optional[str] = None
    dob_or_year: Optional[str] = None
    gender: Optional[str] = None
    address: Optional[str] = None
    confidence: float
    is_address_bearing: bool
    raw_ocr_excerpt_sanitized: str

class CrossDocumentMatchReport(BaseModel):
    name_similarity_score: float
    name_match_status: str  # EXACT_MATCH | HIGH_CONSISTENCY | PARTIAL_MATCH | MISMATCH
    father_name_similarity_score: float
    father_name_match_status: str
    id_number_matches_caf_poi: bool
    address_overlap_score: float
    overall_cross_match_score: float
    verdict: str  # AUTO_APPROVED | HITL_REVIEW_REQUIRED | FRAUD_FLAG_REJECTED
    discrepancies: List[str]

class DossierKYCRecord(BaseModel):
    dossier_id: str
    total_pages: int
    caf_record: AirtelCAFRecord
    attached_id_proofs: List[ExtractedIDProof]
    cross_document_match: Optional[CrossDocumentMatchReport] = None
    processing_time_ms: float
```

### 6.2 Backward-Compatible REST API Design
- **Existing `POST /api/v1/kyc/extract`**: Unchanged, returns `AirtelCAFRecord` for single-image backwards compatibility.
- **New `POST /api/v1/kyc/dossier/extract`**: Accepts `.pdf` or multi-file uploads, returning `DossierKYCRecord`.
- **Existing `POST /api/v1/kyc/parse-sample`**: Returns `AirtelCAFRecord` with fixed OMR (`Individual`).

---

## 7. OpenMP Threading & Concurrency Controls
In `api.py` and `_bootstrap.py`:
```python
import os
os.environ["OMP_THREAD_LIMIT"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
```
Eliminates CPU thrashing across 8 worker processes during peak 30,000 docs/day ingestion.
