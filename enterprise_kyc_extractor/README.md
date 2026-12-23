# 📡 DocuForge Enterprise Telecom KYC Appliance
**Specialized Subsystem:** High-Speed Automated Extraction & Forensic Verification for Indian Telecom CAFs  
**Target Form Formats:** Bharti Airtel Prepaid/Postpaid Customer Acquisition Forms (CAF), Jio, Vodafone-Idea, BSNL KYC Enrolments

---

## 🚀 Overview

The `enterprise_kyc_extractor` is a production-grade, self-contained document intelligence micro-product. It is designed to run completely standalone or as an integrated service within DocuForge AI.

### Capabilities:
- **Comb-Box Digit Segmentation:** Mathematical & morphological segmentation for 12-digit Aadhaar, 10-digit Mobile, 20-digit SIM ICCID, and 6-digit PIN code boxes.
- **OMR Checkbox Detection:** Optical Mark Recognition with ink-density analysis for Gender (`Male`/`Female`) and Subscriber Status (`Individual`/`Corporate`).
- **Biometric & Audit Evidence Cropping:** Automated facial passport photo isolation, declaration signature extraction, and retailer blue-stamp detection.
- **TRAI Regulatory Compliance & Verification:**
  - **Aadhaar Verhoeff Checksum Algorithm** ($O(N)$ permutation/multiplication).
  - **SIM ICCID Validation:** Confirms 20 digits, `8991` India telecom prefix.
  - **Cross-Section Consistency:** Compares Top Aadhaar vs POI vs POA across the document.
  - **PIN Code to State Mapping:** Validates postal prefix against state jurisdiction.

---

## 🛠️ Standalone Usage (CLI)

Process any scanned CAF image from the command line:

```bash
# Run standalone extraction on a CAF scan
python -m enterprise_kyc_extractor.cli --image data/samples/airtel_caf_sample.jpg --output kyc_result.json --evidence-dir evidence_crops/
```

### Output:
- **`kyc_result.json`**: Complete structured JSON record matching `AirtelCAFRecord`.
- **`evidence_crops/`**:
  - `customer_photo.jpg`: Extracted facial photograph of the subscriber.
  - `customer_signature.png`: Extracted customer declaration signature.
  - `retailer_stamp.png`: Extracted retailer authorization rubber stamp.
  - `employee_stamp.png`: Extracted Airtel officer verification stamp.

---

## 🌐 Standalone Microservice API

Run the dedicated enterprise KYC microservice:

```bash
uvicorn enterprise_kyc_extractor.api:app --host 0.0.0.0 --port 8080 --reload
```

### Endpoints:
- `POST /api/v1/extract-caf`: Ingests multipart image file $\rightarrow$ returns verified JSON.
- `GET /api/v1/health`: Service health and supported telecom form versions.
- Interactive Swagger UI: `http://localhost:8080/docs`

---

## 🧪 Automated Test Suite

Run the dedicated test suite:

```bash
pytest enterprise_kyc_extractor/tests/ -v
```

