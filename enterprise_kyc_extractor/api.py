
"""
DocuForge Enterprise Telecom KYC - Standalone Microservice API
FastAPI application for automated enterprise KYC ingestion, NLP analysis, and HITL manual review routing.
"""

import shutil
import tempfile
from pathlib import Path
from typing import Optional, Dict, Any
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Query, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from enterprise_kyc_extractor.models import AirtelCAFRecord
from enterprise_kyc_extractor.parser import AirtelCAFParser
from extraction.universal_extractor import UniversalDocumentExtractor

app = FastAPI(
    title="DocuForge Universal AI Document Intelligence Platform",
    version="2.0.0",
    description="Enterprise Universal Document Extraction, Multi-Modal Classification, Statutory Verification, and Telecom KYC Compliance."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

parser_instance = AirtelCAFParser(evidence_dir=Path("evidence_output"))
universal_extractor = UniversalDocumentExtractor()
_qwen_vlm_engine = None
_egm_grounding_engine = None


def get_qwen_engine():
    global _qwen_vlm_engine
    if _qwen_vlm_engine is None:
        from ocr.vlm_qwen_gpu import LocalQwen2VLMEngine
        _qwen_vlm_engine = LocalQwen2VLMEngine(device="cuda:0")
    return _qwen_vlm_engine


def get_egm_engine():
    global _egm_grounding_engine
    if _egm_grounding_engine is None:
        from extraction.egm_grounding_engine import NVIDIAEGM4BVisualGroundingEngine
        _egm_grounding_engine = NVIDIAEGM4BVisualGroundingEngine()
    return _egm_grounding_engine


@app.get("/api/v1/health", tags=["System Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "DocuForge Universal AI Document Intelligence Platform",
        "supported_documents": [
            "Invoice / Receipt",
            "Resume / CV",
            "Bank Statement",
            "Aadhaar Card",
            "PAN Card",
            "Voter ID",
            "Bharti Airtel Prepaid / Postpaid CAF",
            "Educational Certificate",
            "Agreement & Contract",
            "Medical & Business Documents"
        ],
        "default_confidence_threshold": 0.85
    }


@app.post("/api/v1/documents/extract", tags=["Universal Document Intelligence"])
def extract_universal_document(
    file: UploadFile = File(..., description="Document file to extract (PDF, PNG, JPG, JPEG, BMP, TIFF)")
):
    """
    Master Universal Document Intelligence & Extraction Endpoint.
    Accepts any uploaded document, automatically classifies into one of 13 categories
    (Invoice, Resume, Bank Statement, Aadhaar, PAN, Voter ID, Telecom CAF, or Generic Document),
    and executes dynamic layout analysis, reading-order XY-Cut sorting, and field-level grounding.
    Guarantees 100% request isolation with zero hardcoded fallbacks.
    Runs in dedicated worker thread pool to prevent blocking the async event loop.
    """
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file provided in upload request")

    VALID_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    ext = Path(file.filename).suffix.lower() if file.filename else ""
    if ext not in VALID_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Supported formats: {', '.join(sorted(VALID_EXTENSIONS))}"
        )

    file_bytes = file.file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty (0 bytes received)")

    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds maximum permitted 50MB threshold"
        )

    try:
        res = universal_extractor.process(
            file_bytes=file_bytes,
            filename=file.filename,
            content_type=file.content_type
        )
        if res.get("status") in ("unsupported_document", "processing_failed"):
            return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content=res)
        return res
    except Exception as ex:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Universal extraction failed: {str(ex)}"
        )


@app.post("/api/v1/extract-caf", response_model=AirtelCAFRecord, tags=["Telecom Extraction"])
def extract_airtel_caf(
    file: UploadFile = File(...),
    confidence_threshold: float = Query(0.85, ge=0.0, le=1.0, description="Minimum confidence threshold. Below this, items map to Manual Review.")
):
    """
    Ingests scanned Airtel CAF document (PDF or image) and executes dynamic multi-page OCR,
    telecom entity extraction, statutory proof verification, and HITL manual review routing.
    """
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file uploaded")

    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir) / file.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        record = parser_instance.parse(temp_path, confidence_threshold=confidence_threshold)
        return record
    except Exception as ex:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"KYC Extraction failed: {str(ex)}"
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/api/v1/process-caf-pipeline", tags=["Telecom Extraction"])
def process_caf_full_pipeline(
    file: UploadFile = File(...)
):
    """
    Executes the end-to-end multi-page intelligence, RapidOCR, entity extraction,
    identity cross-reconciliation and unified compliance engine directly on the uploaded CAF PDF.
    Returns the complete forensic telemetry and compliance decision JSON.
    """
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file uploaded")

    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir) / file.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        from scripts.process_15_reserve_caf_pdfs import process_15_pdf
        from preprocessing.stamp_detector import StampDetector
        detector = StampDetector()
        res = process_15_pdf(str(temp_path), parser_instance.ocr_engine, detector, {}, index=1, total=1)
        return res
    except Exception as ex:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline processing failed: {str(ex)}"
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/api/v1/extract-qwen2vl", tags=["Qwen2-VL Vision-Language Model"])
def extract_with_qwen2_vl(
    file: UploadFile = File(...),
    page_number: int = Query(1, ge=1, description="Page number to inspect (1 for CAF, 2 for attached proof)")
):
    """
    Executes NVIDIA CUDA accelerated Qwen2-VL-2B-Instruct Vision-Language Model
    zero-shot document intelligence directly on the uploaded document page.
    Extracts customer personal info, address, statutory proof IDs, ink seals, and signatures.
    """
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file uploaded")

    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir) / file.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        engine = get_qwen_engine()
        use_cpu_fallback = not engine.is_available()

        if temp_path.suffix.lower() == ".pdf":
            import fitz
            doc = fitz.open(str(temp_path))
            idx = max(0, min(page_number - 1, len(doc) - 1))
            page = doc[idx]
            pix = page.get_pixmap(dpi=150)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            if pix.n == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            elif pix.n == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            page_info = f"Page {idx + 1} of {len(doc)}"
            doc.close()
        else:
            img = cv2.imread(str(temp_path))
            if img is None:
                raise ValueError(f"Could not load image: {temp_path.name}")
            page_info = "Raster Image"

        if use_cpu_fallback:
            logger.info("Qwen2-VL GPU unavailable. Utilizing CPU Universal Extractor fallback.")
            with open(temp_path, "rb") as f_in:
                fb = f_in.read()
            u_res = universal_extractor.process(file_bytes=fb, filename=file.filename)
            res = u_res.get("extracted_data", {})
            gpu_stats = {
                "cuda_available": False,
                "engine": "RapidOCR + Neural Layout Engine (CPU Fallback)",
                "note": "CUDA GPU unavailable; transparently executed via production CPU pipeline."
            }
            device_label = "cpu"
            model_label = "Qwen2-VL (CPU-Fallback: RapidOCR + Neural Layout Engine)"
        else:
            try:
                res = engine.extract_structured_fields(img)
                gpu_stats = engine.get_gpu_stats()
                device_label = engine.device
                model_label = "Qwen/Qwen2-VL-2B-Instruct"
            except Exception as e_gpu:
                logger.warning("Qwen2-VL GPU inference exception: %s. Engaging graceful CPU fallback.", e_gpu)
                with open(temp_path, "rb") as f_in:
                    fb = f_in.read()
                u_res = universal_extractor.process(file_bytes=fb, filename=file.filename)
                res = u_res.get("extracted_data", {})
                gpu_stats = {
                    "cuda_available": False,
                    "engine": "RapidOCR + Neural Layout Engine (CPU Fallback)",
                    "note": f"GPU inference redirected to CPU fallback: {str(e_gpu)}"
                }
                device_label = "cpu"
                model_label = "Qwen2-VL (CPU-Fallback: RapidOCR + Neural Layout Engine)"

        return {
            "status": "success",
            "model": model_label,
            "device": device_label,
            "document_name": file.filename,
            "page_processed": page_info,
            "extracted_fields": res,
            "gpu_hardware_telemetry": gpu_stats
        }
    except HTTPException:
        raise
    except Exception as ex:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Qwen2-VL inference failed: {str(ex)}"
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/api/v1/extract-egm", tags=["NVIDIA EGM-4B Visual Grounding"])
def extract_with_nvidia_egm(
    file: UploadFile = File(..., description="Uploaded document (PDF, PNG, JPG, JPEG, BMP, TIFF) to process with NVIDIA EGM-4B")
):
    """
    Executes actual NVIDIA EGM-4B Visual Grounding, Region Localization,
    lossless physical image cropping, and OCR/HTR engine routing.
    Returns structured fields associated with ground-truth coordinates.
    Runs in dedicated worker thread pool to prevent blocking the async event loop.
    """
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file provided in upload request")

    VALID_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    ext = Path(file.filename).suffix.lower() if file.filename else ""
    if ext not in VALID_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Supported formats: {', '.join(sorted(VALID_EXTENSIONS))}"
        )

    file_bytes = file.file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty (0 bytes received)")

    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds maximum permitted 50MB threshold"
        )

    from app.core.security import sanitize_filename
    safe_name = sanitize_filename(file.filename)
    temp_dir = tempfile.mkdtemp(prefix="docuforge_egm_")
    temp_path = Path(temp_dir) / safe_name

    try:
        with open(temp_path, "wb") as buffer:
            buffer.write(file_bytes)

        import uuid
        engine = get_egm_engine()
        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        pages = []

        if ext == ".pdf":
            try:
                from extraction.pdf_raster_utils import try_extract_native_1to1_raster
                doc = fitz.open(str(temp_path))
                if len(doc) == 0:
                    raise ValueError("PDF document contains 0 pages.")
                for p_idx in range(len(doc)):
                    page = doc[p_idx]
                    img, _ = try_extract_native_1to1_raster(doc, page)
                    if img is None:
                        pix = page.get_pixmap(dpi=200)
                        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                        if pix.n == 4:
                            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
                        elif pix.n == 3:
                            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                        elif pix.n == 1:
                            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                    pages.append((p_idx + 1, img, None))
                doc.close()
            except Exception as pdf_err:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Corrupted or unreadable PDF: {str(pdf_err)}"
                )
        else:
            img = cv2.imread(str(temp_path))
            if img is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unprocessable or corrupted image file: {file.filename}"
                )
            pages.append((1, img, None))

        result = engine.process_document_pages(pages, filename=file.filename, doc_id=doc_id)
        return result.model_dump()
    except HTTPException:
        raise
    except Exception as ex:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"NVIDIA EGM-4B execution failed: {str(ex)}"
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def start_server(host: str = "::", port: int = 8080):
    """
    Launches FastAPI server with dual-stack socket listening.
    Ensures seamless connectivity on Windows across both IPv6 (localhost / ::1) and IPv4 (127.0.0.1 / 0.0.0.0).
    """
    import socket
    import uvicorn

    sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    except Exception:
        pass
    sock.bind((host, port))
    sock.listen(2048)

    print(f"DocuForge AI Server listening on dual-stack port {port} (IPv4 + IPv6)")
    config = uvicorn.Config(app, host=None, port=None, log_level="info")
    server = uvicorn.Server(config)
    server.run(sockets=[sock])


if __name__ == "__main__":
    start_server()

